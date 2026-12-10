"""策略网络：静态表示的表、实体记录压缩成槽、transformer 主干、候选动作打分头和价值头；
采样端和评测用的两档长度的前向、学习端的前向，以及权重文件。

结构写在 docs/training-design.md 的"网络"一节；改这里要同时改那里。
"""

from __future__ import annotations

import contextlib
import copy
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from neowmind.host_protocol import CANDIDATE_FIELD_COUNT, ENTITY_FIELD_COUNT, GLOBAL_FIELD_COUNT
from neowmind.network_inputs import (
    CANDIDATE_NUMBERS,
    CATEGORY_SLOTS,
    ENTITY_IDS,
    ENTITY_NUMBERS,
    GLOBAL_IDS,
    GLOBAL_NUMBERS,
    ASCENSION_SWITCHES,
    KIND_SLOTS,
    POOL_TYPES,
    ZONE_SLOTS,
    FrameEncoder,
    RawBatch,
    SlotPlan,
    StaticInputs,
    fallback_length,
)

# 主干的四档（ADR 0004）：宽度 × 层数。取哪一档按 Colab G4 上整局的训练速率由定数试跑定（ADR 0019）。
SIZES = {"128x4": (128, 4), "192x4": (192, 4), "256x4": (256, 4), "256x6": (256, 6)}
HEAD_WIDTH = 64
# 价值头的 8 个输出，含义见 docs/training-design.md "价值头"。
VALUE_OUTPUTS = 8
# 打分头最后一层的两组权重。
IN_COMBAT, OUT_OF_COMBAT = 0, 1
# 采样端常用档的临时值，定数试跑之后改成定数清单里的数。
DEFAULT_COMMON_LENGTH = 96
WEIGHTS_FORMAT = 1


class Block(nn.Module):
    """pre-norm 的 transformer 层：头宽 64，FFN 4 倍宽，GELU，键带掩码。不带任何按位置编号的参数。"""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.heads = width // HEAD_WIDTH
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.ff1 = nn.Linear(width, 4 * width)
        self.ff2 = nn.Linear(4 * width, width)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        rows, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(rows, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask)
        x = x + self.proj(attended.transpose(1, 2).reshape(rows, length, width))
        return x + self.ff2(F.gelu(self.ff1(self.norm2(x))))


class ForwardOutputs(NamedTuple):
    """一次前向的结果。"""

    scores: torch.Tensor  # (行, 候选动作) float32，没有的候选动作是 -inf
    values: torch.Tensor  # (行, 8) float32
    score_inputs: torch.Tensor  # (行, 候选动作, 宽度)，打分头最后一层的输入；学习端拿它折算整局偏好的长度


class PolicyNetwork(nn.Module):
    """从一批原始帧算出每个候选动作的分数和价值头的 8 个输出。"""

    def __init__(self, size: str, static: StaticInputs) -> None:
        super().__init__()
        if size not in SIZES:
            raise ValueError(f"网络档位只有 {sorted(SIZES)}，没有 {size!r}")
        width, layers = SIZES[size]
        self.size = size
        self.width = width
        self.vocabulary_sha256 = static.vocabulary_sha256
        self.columns_sha256 = static.columns_sha256
        self.encoder = FrameEncoder()

        # 静态表示：编号嵌入 + 内容表的行过一层隐层的 MLP + 点名实体的编号嵌入取平均后的投影。
        self.register_buffer("row_features", static.row_features, persistent=False)
        self.register_buffer("has_row", static.has_row, persistent=False)
        self.register_buffer("has_levels", static.has_levels, persistent=False)
        self.register_buffer("names", static.names, persistent=False)
        self.id_embedding = nn.Embedding(static.vocabulary_size, width)
        self.row_mlp = nn.Sequential(nn.Linear(static.row_features.shape[-1], width), nn.GELU(), nn.Linear(width, width))
        self.row_flag = nn.Embedding(2, width)
        self.level_embedding = nn.Embedding(static.upgrade_levels, width)
        self.named = nn.Linear(width, width, bias=False)

        # 实体记录：种类、所在区域、归属的种类，主编号的静态表示，各格辅助编号的静态表示各过一个投影，数值的投影。
        self.kind = nn.Embedding(KIND_SLOTS, width)
        self.zone = nn.Embedding(ZONE_SLOTS, width)
        self.owner_kind = nn.Embedding(KIND_SLOTS, width)
        self.record_ids = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in ENTITY_IDS)
        self.record_numbers = nn.Linear(3 * len(ENTITY_NUMBERS), width)

        # 池化槽：加权平均和逐维取最大拼起来过一个线性层，加张数项，加这个槽自己的种类嵌入。
        self.pool_mix = nn.Linear(2 * width, width, bias=False)
        self.pool_count = nn.Linear(1, width)
        self.pool_kind = nn.Embedding(1 + POOL_TYPES, width)

        # 全局槽。
        self.global_numbers = nn.Linear(3 * len(GLOBAL_NUMBERS) + ASCENSION_SWITCHES, width)
        self.occasion = nn.Embedding(CATEGORY_SLOTS, width)
        self.purpose = nn.Embedding(CATEGORY_SLOTS, width)
        self.global_ids = nn.ModuleList(nn.Linear(width, width, bias=False) for _ in GLOBAL_IDS)

        self.blocks = nn.ModuleList(Block(width) for _ in range(layers))
        self.final_norm = nn.LayerNorm(width)

        # 候选动作打分头：两个指针各一个投影，加类别嵌入、数值投影、全局槽输出的投影，过 GELU 和一层隐层；
        # 最后一层分战斗内、战斗外两组权重，没有偏置（对 softmax 不起作用）。
        self.category = nn.Embedding(CATEGORY_SLOTS, width)
        self.candidate_numbers = nn.Linear(3 * len(CANDIDATE_NUMBERS), width)
        self.pointers = nn.ModuleList(nn.Linear(width, width) for _ in range(2))
        self.candidate_global = nn.Linear(width, width)
        self.score_hidden = nn.Linear(width, width)
        self.score_weights = nn.Parameter(torch.empty(2, width).uniform_(-(width**-0.5), width**-0.5))

        # 价值头：全局槽的输出过两层 MLP。
        self.value_hidden = nn.Linear(width, width)
        self.value_out = nn.Linear(width, VALUE_OUTPUTS)

    def static_table(self) -> torch.Tensor:
        """按词表编号和升级级数算好的静态表示，(词表容量, 升级级数, 宽度)。编号 0 是零。"""
        ids = self.id_embedding.weight
        rows = self.row_mlp(self.row_features) * self.has_row[:, None, None]
        named_mask = self.names != 0
        named = (F.embedding(self.names, ids) * named_mask[..., None]).sum(dim=1)
        named = named / named_mask.sum(dim=1, keepdim=True).clamp(min=1)
        table = ids[:, None] + rows + self.row_flag(self.has_row.long())[:, None] + self.named(named)[:, None]
        table = table + self.level_embedding.weight[None] * self.has_levels[:, None, None]
        not_padding = torch.arange(ids.shape[0], device=ids.device) != 0
        return table * not_padding[:, None, None]

    def forward(
        self,
        batch: RawBatch,
        plan: SlotPlan,
        attention_length: int,
        table: torch.Tensor,
        offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """分数和价值头的 8 个输出，见 outputs。"""
        outputs = self.outputs(batch, plan, attention_length, table, offsets)
        return outputs.scores, outputs.values

    def outputs(
        self,
        batch: RawBatch,
        plan: SlotPlan,
        attention_length: int,
        table: torch.Tensor,
        offsets: torch.Tensor,
    ) -> ForwardOutputs:
        """分数 (行, 候选动作) float32，没有的候选动作是 -inf；价值头 (行, 8) float32；打分头最后一层的输入。

        attention_length 必须不小于这次前向里最多的过注意力条数：网络一侧不截断。指针悬空的帧不计入这个最多条数，
        它指向这次补齐长度之外的指针槽按没有指针处理。offsets 是每一行加在战斗外那组权重上的偏移 (行, 宽度)，
        战斗内的行不加。
        """
        sequence = self.encode(batch, plan, attention_length, table)
        positions = torch.arange(attention_length, device=sequence.device)
        key_mask = (positions[None, :] < plan.attention_count[:, None])[:, None, None, :]
        x = sequence
        for block in self.blocks:
            x = block(x, key_mask)
        h = self.final_norm(x)
        values = self.value_out(F.gelu(self.value_hidden(h[:, 0]))).float()

        category, numbers = self.encoder.candidate_inputs(batch)
        hidden = self.category(category) + self.candidate_numbers(numbers) + self.candidate_global(h[:, 0])[:, None]
        for index, projection in enumerate(self.pointers):
            slot = plan.pointer_slot[..., index]
            inside = (slot >= 0) & (slot < attention_length)
            at = torch.gather(h, 1, slot.clamp(0, attention_length - 1)[..., None].expand(-1, -1, h.shape[-1]))
            hidden = hidden + projection(at) * inside[..., None]
        final_input = F.gelu(self.score_hidden(F.gelu(hidden)))
        vector = torch.where(plan.in_combat[:, None], self.score_weights[IN_COMBAT], self.score_weights[OUT_OF_COMBAT] + offsets)
        scores = torch.einsum("bcd,bd->bc", final_input, vector.to(final_input.dtype)).float()
        return ForwardOutputs(scores.masked_fill(~plan.candidate_valid, float("-inf")), values, final_input)

    def encode(self, batch: RawBatch, plan: SlotPlan, attention_length: int, table: torch.Tensor) -> torch.Tensor:
        """进主干之前的注意力序列 (行, attention_length, 宽度)。"""
        records = self.record_embeddings(batch, table)
        positions = torch.arange(attention_length, device=records.device)

        # 逐条过注意力的记录各占一个槽；能力、意图、选项成员按权重加进所属记录的槽。
        assign = (plan.record_target[:, None, :] == positions[None, :, None]).to(records.dtype) * plan.record_weight[:, None, :]
        sequence = torch.bmm(assign, records)

        # 池化槽。
        kinds = torch.arange(1, 1 + POOL_TYPES, device=records.device)
        membership = plan.pool_type[:, None, :] == kinds[None, :, None]
        weights = membership.to(records.dtype) * plan.pool_weight[:, None, :]
        total = weights.sum(dim=-1)
        mean = torch.bmm(weights, records) / total.clamp(min=1)[..., None]
        maxima = []
        for index in range(POOL_TYPES):
            member = membership[:, index, :, None]
            best = records.masked_fill(~member, float("-inf")).amax(dim=1)
            maxima.append(torch.where(member.any(dim=1), best, 0.0))
        maximum = torch.stack(maxima, dim=1).to(mean.dtype)
        pooled = self.pool_mix(torch.cat((mean, maximum), dim=-1)) + self.pool_count(total.log1p()[..., None]) + self.pool_kind.weight[1:]
        place = plan.pool_position[:, None, 1:] == positions[None, :, None]
        sequence = sequence + torch.bmm(place.to(pooled.dtype), pooled)

        # 全局槽在第 0 位。
        numbers, occasion, purpose, ids = self.encoder.global_inputs(batch)
        glob = self.global_numbers(numbers) + self.occasion(occasion) + self.purpose(purpose)
        levels = table.shape[1]
        flat = table.reshape(-1, table.shape[-1])
        for index, projection in enumerate(self.global_ids):
            glob = glob + projection(F.embedding(ids[:, index] * levels, flat))
        return torch.cat((glob[:, None].to(sequence.dtype), sequence[:, 1:]), dim=1)

    def record_embeddings(self, batch: RawBatch, table: torch.Tensor) -> torch.Tensor:
        """每条实体记录压缩之前的嵌入 (行, 记录, 宽度)。"""
        kind, zone, owner_kind, main_id, level, ids, numbers = self.encoder.entity_inputs(batch)
        levels = table.shape[1]
        flat = table.reshape(-1, table.shape[-1])
        record = self.kind(kind) + self.zone(zone) + self.owner_kind(owner_kind)
        record = record + F.embedding(main_id * levels + level.clamp(max=levels - 1), flat) + self.record_numbers(numbers)
        for index, projection in enumerate(self.record_ids):
            record = record + projection(F.embedding(ids[..., index] * levels, flat))
        return record


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device.type, dtype=torch.float16) if enabled else contextlib.nullcontext()


def learner_forward(
    network: PolicyNetwork,
    batch: RawBatch,
    offsets: torch.Tensor | None = None,
    *,
    fp16: bool = True,
) -> ForwardOutputs:
    """学习端的前向：静态表示的表这一次现算（带梯度），过注意力的条数补到本小批最多的那一帧。

    实体记录和候选动作的长度由 raw_batch 补到本小批最长；换哪种长度都用同一份权重。
    """
    device = batch.globals.device
    if offsets is None:
        offsets = torch.zeros(batch.globals.shape[0], network.width, device=device)
    with _autocast(device, fp16):
        plan = network.encoder.plan(batch)
        length = int(plan.attention_count.max())
        return network.outputs(batch, plan, length, network.static_table(), offsets)


class SamplingOutputs(NamedTuple):
    """采样端和评测的一次前向的结果。"""

    scores: torch.Tensor  # (行, 候选动作) float32，没有的候选动作是 -inf
    values: torch.Tensor  # (行, 8) float32
    attention_length: int  # 这次补到的过注意力条数：等于保底档时就是走了保底档
    dangling: list[bool]  # 每一行的指针有没有悬空，见 FrameEncoder.dangling
    attention_count_max: int  # 这次前向实际最多的过注意力条数，不计指针悬空的帧


class SamplingForward(nn.Module):
    """采样端和评测的前向：用存好的静态表示的表，实体记录和候选动作固定按帧的上限。

    过注意力的条数分两档：一次前向里每一帧都放得进常用档就走常用档，否则这次前向的全部帧都走保底档。
    common_length 给 None 时总走保底档（评测）。compiled 为真时两档各编译一张固定形状的图；默认的
    reduce-overhead 用 CUDA graph，输出在返回前复制一份，下一次前向不会覆盖它。
    建时复制一份网络，之后传进来的那一份怎么变都不影响这里；换权重只能经 load_weights，静态表示的表随之重算。
    """

    def __init__(
        self,
        network: PolicyNetwork,
        *,
        entity_limit: int,
        candidate_limit: int,
        common_length: int | None = DEFAULT_COMMON_LENGTH,
        compiled: bool = False,
        compile_mode: str | None = "reduce-overhead",
        fp16: bool = True,
    ) -> None:
        super().__init__()
        self.network = copy.deepcopy(network)
        self.entity_limit = entity_limit
        self.candidate_limit = candidate_limit
        self.fallback_length = fallback_length(entity_limit)
        if common_length is not None and not 0 < common_length <= self.fallback_length:
            raise ValueError(f"常用档 {common_length} 应在 1 到保底档 {self.fallback_length} 之间")
        self.common_length = common_length
        self.compiled = compiled
        self.fp16 = fp16
        self.register_buffer("table", self._compute_table(), persistent=False)
        if compiled:
            self._screen = torch.compile(self._screened_counts, dynamic=False)
            self._run = torch.compile(self._scores_and_values, dynamic=False, mode=compile_mode)
        else:
            self._screen = self._screened_counts
            self._run = self._scores_and_values

    @torch.no_grad()
    def _compute_table(self) -> torch.Tensor:
        with _autocast(self.network.id_embedding.weight.device, self.fp16):
            return self.network.static_table().float()

    @torch.no_grad()
    def load_weights(self, state_dict: dict[str, torch.Tensor]) -> None:
        """换一份权重，并重算静态表示的表。"""
        self.network.load_state_dict(state_dict)
        self.table.copy_(self._compute_table())

    @torch.no_grad()
    def warm_up(self, rows: int) -> None:
        """拿一批全零的帧把各档长度各走一遍。编译路径上每个形状第一次走要编译一张图，放在开打之前做掉。"""
        device = self.table.device
        batch = RawBatch(
            torch.zeros(rows, GLOBAL_FIELD_COUNT, dtype=torch.int32, device=device),
            torch.zeros(rows, self.entity_limit, ENTITY_FIELD_COUNT, dtype=torch.int32, device=device),
            torch.zeros(rows, self.candidate_limit, CANDIDATE_FIELD_COUNT, dtype=torch.int32, device=device),
        )
        offsets = torch.zeros(rows, self.network.width, device=device)
        self._screen(batch)
        for length in {self.common_length, self.fallback_length} - {None}:
            self._run(batch, offsets, length)

    def _screened_counts(self, batch: RawBatch) -> torch.Tensor:
        """(1 + 行,) long，好一次读回：第 0 个是指针没有悬空的帧里最多的过注意力条数，其后每一行 1 表示这一帧的指针悬空。"""
        encoder = self.network.encoder
        dangling = encoder.dangling(batch)
        longest = torch.where(dangling, 0, encoder.plan(batch).attention_count).amax()
        return torch.cat((longest[None], dangling.long()))

    def _scores_and_values(self, batch: RawBatch, offsets: torch.Tensor, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        with _autocast(batch.globals.device, self.fp16):
            plan = self.network.encoder.plan(batch)
            return self.network(batch, plan, length, self.table, offsets)

    @torch.no_grad()
    def forward(self, batch: RawBatch, offsets: torch.Tensor | None = None) -> SamplingOutputs:
        """见 SamplingOutputs。悬空的行照样算出分数，但不合协议，调用方不拿它抽动作；它不让这次前向走保底档，
        也不计入实际最多的条数（与选档同一口径）。"""
        if batch.entities.shape[1] != self.entity_limit or batch.candidates.shape[1] != self.candidate_limit:
            raise ValueError("采样端的批要按帧的上限补齐实体记录和候选动作")
        if offsets is None:
            offsets = torch.zeros(batch.globals.shape[0], self.network.width, device=batch.globals.device)
        longest, *flags = self._screen(batch).tolist()
        if self.common_length is not None and longest <= self.common_length:
            length = self.common_length
        else:
            length = self.fallback_length
        scores, values = self._run(batch, offsets, length)
        if self.compiled:
            scores, values = scores.clone(), values.clone()
        return SamplingOutputs(scores, values, length, [flag == 1 for flag in flags], longest)


class WeightsMismatch(ValueError):
    """权重文件记下的词表哈希、内容表列清单的哈希与当前的不符。"""


def save_weights(network: PolicyNetwork, path: Path) -> None:
    """权重文件：档位、词表哈希、内容表列清单的哈希和全部参数。"""
    torch.save(
        {
            "format": WEIGHTS_FORMAT,
            "size": network.size,
            "vocabulary_sha256": network.vocabulary_sha256.hex(),
            "content_columns_sha256": network.columns_sha256.hex(),
            "state": network.state_dict(),
        },
        path,
    )


def load_weights(path: Path, static: StaticInputs) -> PolicyNetwork:
    """读权重文件建网络。词表哈希或内容表列清单的哈希与这次握手算出的不符时拒绝加载。"""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != WEIGHTS_FORMAT:
        raise WeightsMismatch(f"权重文件的格式是 {saved.get('format')!r}，应为 {WEIGHTS_FORMAT}")
    for key, current in (("vocabulary_sha256", static.vocabulary_sha256), ("content_columns_sha256", static.columns_sha256)):
        if saved[key] != current.hex():
            raise WeightsMismatch(f"权重文件的 {key} 是 {saved[key]}，这次握手算出的是 {current.hex()}")
    network = PolicyNetwork(saved["size"], static)
    network.load_state_dict(saved["state"])
    return network
