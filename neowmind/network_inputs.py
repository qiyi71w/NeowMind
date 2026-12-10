"""从宿主的帧到网络的输入：数值的固定变换、内容表取列、帧里各字段归哪一族、每一帧的槽位安排。

宿主只传原始值，这里的变换全在训练程序一侧做，不带任何随训练变化的统计量。规则写在
docs/training-design.md 的"输入"一节；改这里要同时改那里。
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn

from neowmind.host_protocol import (
    ABSENT,
    CANDIDATE_FIELD_COUNT,
    ENTITY_FIELD_COUNT,
    FACT_FIELD_COUNT,
    FACT_SLOT_COUNT,
    GLOBAL_CANDIDATE_COUNT,
    GLOBAL_ENTITY_COUNT,
    GLOBAL_FIELD_COUNT,
)

# ---------------------------------------------------------------------------
# 数值的固定变换
# ---------------------------------------------------------------------------

SMALL = "small"  # 小计数：除以 16
LARGE = "large"  # 大数量：除以 256
SWITCH = "switch"  # 开关：0 和 1 直接进
DIVISORS = {SMALL: 16.0, LARGE: 256.0, SWITCH: 1.0}
LINEAR_CLIP = 8.0


def linear_part(values: torch.Tensor, divisor: float | torch.Tensor) -> torch.Tensor:
    """线性那一份：除以 2 的幂，截到 ±8。values 是 float32。"""
    return (values / divisor).clamp(-LINEAR_CLIP, LINEAR_CLIP)


def log_part(values: torch.Tensor) -> torch.Tensor:
    """对数那一份：带符号的 log1p。values 是 float32。"""
    return values.sign() * values.abs().log1p()


# ---------------------------------------------------------------------------
# 内容表的列和静态表示的输入
# ---------------------------------------------------------------------------

# 内容表里取值是词表编号的单值属性，按取值各成一个开关列。
_CATEGORY_KEYS = ("type", "rarity", "target_type", "usage", "stack_type")
# 宿主导出、但不进网络的键：卡所属的卡池。
_EXCLUDED_KEYS = ("pool",)
# 数值属性和它们归的族。
_NUMBER_KEYS = {"max_upgrade_level": SMALL, "min_initial_hp": LARGE, "max_initial_hp": LARGE}
# 开关属性。
_SWITCH_KEYS = (
    "can_be_generated_in_combat",
    "gains_block",
    "has_turn_end_in_hand_effect",
    "is_stackable",
    "has_upon_pickup_effect",
    "spawns_pets",
    "adds_pet",
    "is_allowed_in_shops",
    "allow_negative",
)
# 效果签名里的指令和钩子：至少两个官方模型用到才单列。
_SIGNATURE_KEYS = {"commands": "command", "hooks": "hook"}
# 每个升级级数各有一份的属性。费用和星费的 -1 是哨兵："不能打出"、"没有星费"。
_LEVEL_NUMBER_KEYS = {"cost": SMALL, "star_cost": SMALL}
_LEVEL_SWITCH_KEYS = ("costs_x", "star_costs_x")
_LEVEL_SENTINEL = -1
# 数值变量的类型名（去掉尖括号里的类型参数）含这些词之一时归大数量一族，其余归小计数一族。
LARGE_VARIABLE_MARKS = ("Damage", "Block", "Hp", "Heal", "Gold")
_OTHER_VARIABLES = "var_other_count"
_DELTA = "delta:"
# Mock 和 Deprecated 的模型照样有行，但不计入"至少两个官方模型"。
_UNOFFICIAL_PREFIXES = ("MOCK_", "DEPRECATED_")


def variable_family(variable_type: str) -> str:
    """一个数值变量归哪一族，只看它的类型名。"""
    base = variable_type.split("<", 1)[0]
    return LARGE if any(mark in base for mark in LARGE_VARIABLE_MARKS) else SMALL


def _is_official(name: str) -> bool:
    namespace, _, entry = name.partition(":")
    return namespace == "model" and not entry.partition(".")[2].startswith(_UNOFFICIAL_PREFIXES)


@dataclass(frozen=True)
class StaticInputs:
    """静态表示要用的、由握手里的词表和内容表算出的东西。按词表编号和升级级数索引，编号 0 和 1 也有行。"""

    vocabulary_size: int
    vocabulary_sha256: bytes
    # 列清单：每列的名字和编码（small、large、switch）。只在本机算出，公开的只有取列规则和它的哈希。
    columns: tuple[tuple[str, str], ...]
    columns_sha256: bytes
    upgrade_levels: int
    row_features: torch.Tensor  # (词表容量, 升级级数, 特征数) float32
    has_row: torch.Tensor  # (词表容量,) float32，1 表示这个编号在内容表里有行
    has_levels: torch.Tensor  # (词表容量,) float32，1 表示这个编号的行按升级级数给值（牌）
    names: torch.Tensor  # (词表容量, 最多点名数) long，点名的实体的词表编号，补 0


def columns_sha256(columns: Sequence[tuple[str, str]]) -> bytes:
    """列清单的哈希：按列的顺序把（名字，编码）写成紧凑的 JSON，取 SHA-256。"""
    text = json.dumps([list(column) for column in columns], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).digest()


def build_static_inputs(vocabulary: bytes, content_table: bytes) -> StaticInputs:
    """按取列规则从词表和内容表算出列清单、每个（编号，升级级数）的特征行和点名的实体。"""
    names = ["<padding>", "<unknown>", *vocabulary.decode("utf-8").splitlines()]
    lines = content_table.decode("utf-8").splitlines()
    if len(lines) != len(names) - 2:
        raise ValueError(f"内容表有 {len(lines)} 行，词表有 {len(names) - 2} 条")
    rows: list[dict] = [{}, {}, *(json.loads(line) for line in lines)]
    official = [_is_official(name) for name in names]

    # 第一遍：数每个指令、钩子、变量列有几个官方模型用到。
    usage: Counter[str] = Counter()
    for vocabulary_id, row in enumerate(rows):
        if not official[vocabulary_id]:
            continue
        used = {f"{_SIGNATURE_KEYS[key]}={item}" for key in _SIGNATURE_KEYS for item in row.get(key, ())}
        used |= {_variable_column(variable) for variable in _all_variables(row)}
        usage.update(used)

    def kept(column: str) -> bool:
        return usage[column] >= 2

    # 第二遍：每个有行的编号按升级级数各一组原始值。
    encodings: dict[str, str] = {}
    levelled: set[str] = set()
    raw: list[list[dict[str, float]] | None] = []
    for row in rows:
        raw.append(_row_levels(row, names, kept, encodings, levelled) if row else None)
    upgrade_levels = max(len(levels) for levels in raw if levels) if any(raw) else 1

    # "再升级会改什么"的差值列：只对随级数变的列，已到最高级或不能升级时为零。
    table: list[list[dict[str, float]] | None] = []
    for levels in raw:
        if levels is None:
            table.append(None)
            continue
        expanded = []
        for level in range(upgrade_levels):
            here = levels[min(level, len(levels) - 1)]
            values = dict(here)
            if level + 1 < len(levels):
                after = levels[level + 1]
                for column in levelled:
                    delta = after.get(column, 0.0) - here.get(column, 0.0)
                    if delta:
                        values[_DELTA + column] = delta
            expanded.append(values)
        table.append(expanded)
    for column in levelled:
        encodings[_DELTA + column] = encodings[column]

    # 全表取值都相同的列去掉。
    columns = []
    for column in sorted(encodings):
        seen = {values.get(column, 0.0) for levels in table if levels for values in levels}
        if len(seen) > 1:
            columns.append((column, encodings[column]))

    width = sum(1 if encoding == SWITCH else 2 for _, encoding in columns)
    raw_values = torch.zeros(len(names), upgrade_levels, len(columns), dtype=torch.float32)
    has_row = torch.zeros(len(names), dtype=torch.float32)
    has_levels = torch.tensor([float("levels" in row) for row in rows])
    for vocabulary_id, levels in enumerate(table):
        if levels is None:
            continue
        has_row[vocabulary_id] = 1.0
        for level, values in enumerate(levels):
            raw_values[vocabulary_id, level] = torch.tensor([values.get(column, 0.0) for column, _ in columns])
    features = torch.zeros(len(names), upgrade_levels, width, dtype=torch.float32)
    offset = 0
    for index, (_, encoding) in enumerate(columns):
        value = raw_values[..., index]
        if encoding == SWITCH:
            features[..., offset] = value
            offset += 1
        else:
            features[..., offset] = linear_part(value, DIVISORS[encoding])
            features[..., offset + 1] = log_part(value)
            offset += 2

    named = [row.get("names", ()) for row in rows]
    named_tensor = torch.zeros(len(names), max(1, max(len(items) for items in named)), dtype=torch.long)
    for vocabulary_id, items in enumerate(named):
        if items:
            named_tensor[vocabulary_id, : len(items)] = torch.tensor(items, dtype=torch.long)

    return StaticInputs(
        vocabulary_size=len(names),
        vocabulary_sha256=hashlib.sha256(vocabulary).digest(),
        columns=tuple(columns),
        columns_sha256=columns_sha256(columns),
        upgrade_levels=upgrade_levels,
        row_features=features,
        has_row=has_row,
        has_levels=has_levels,
        names=named_tensor,
    )


def _all_variables(row: dict) -> list[dict]:
    return [*row.get("vars", ()), *(variable for level in row.get("levels", ()) for variable in level.get("vars", ()))]


def _variable_column(variable: dict) -> str:
    return f"var={variable['type']}:{variable['name']}"


def _row_levels(row: dict, names: list[str], kept, encodings: dict[str, str], levelled: set[str]) -> list[dict[str, float]]:
    """一个有行的编号在各升级级数上的原始值：列名到数。没出现的列是 0。"""
    base: dict[str, float] = {}
    for key, value in row.items():
        if key == "kind":
            _put(base, encodings, f"kind={value}", SWITCH, 1.0)
        elif key in _CATEGORY_KEYS:
            _put(base, encodings, f"{key}={names[value]}", SWITCH, 1.0)
        elif key in _NUMBER_KEYS:
            _put(base, encodings, key, _NUMBER_KEYS[key], float(value))
        elif key in _SWITCH_KEYS:
            _put(base, encodings, key, SWITCH, float(bool(value)))
        elif key == "tags":
            for tag in value:
                _put(base, encodings, f"tag={names[tag]}", SWITCH, 1.0)
        elif key in _SIGNATURE_KEYS:
            for item in value:
                column = f"{_SIGNATURE_KEYS[key]}={item}"
                if kept(column):
                    _put(base, encodings, column, SWITCH, 1.0)
        elif key not in ("vars", "levels", "names", *_EXCLUDED_KEYS):
            raise ValueError(f"内容表里有没见过的键 {key!r}")

    levels = []
    for level in row.get("levels") or [{}]:
        values = dict(base)
        here: dict[str, float] = {}
        for key, value in level.items():
            if key in _LEVEL_NUMBER_KEYS:
                if value == _LEVEL_SENTINEL:
                    _put(here, encodings, f"{key}={_LEVEL_SENTINEL}", SWITCH, 1.0)
                else:
                    _put(here, encodings, key, _LEVEL_NUMBER_KEYS[key], float(value))
            elif key in _LEVEL_SWITCH_KEYS:
                _put(here, encodings, key, SWITCH, float(bool(value)))
            elif key == "keywords":
                for keyword in value:
                    _put(here, encodings, f"keyword={names[keyword]}", SWITCH, 1.0)
            elif key != "vars":
                raise ValueError(f"内容表的升级级数里有没见过的键 {key!r}")
        other = 0
        for variable in [*row.get("vars", ()), *level.get("vars", ())]:
            column = _variable_column(variable)
            if kept(column):
                _put(here, encodings, column, variable_family(variable["type"]), float(variable["value"]))
            else:
                other += 1
        _put(here, encodings, _OTHER_VARIABLES, SMALL, float(other))
        levelled.update(here)
        values.update(here)
        levels.append(values)
    return levels


def _put(values: dict[str, float], encodings: dict[str, str], column: str, encoding: str, value: float) -> None:
    known = encodings.setdefault(column, encoding)
    if known != encoding:
        raise ValueError(f"内容表的列 {column!r} 既是 {known} 又是 {encoding}")
    values[column] = value


# ---------------------------------------------------------------------------
# 帧的字段
# ---------------------------------------------------------------------------

# 实体记录的种类。12–14（充能球、星、友方生物）只占编号，宿主现在不发。
PLAYER, ENEMY, INTENT, POWER, HAND_CARD, PILE_RECORD, RELIC, POTION, OPTION, OPTION_MEMBER, MAP_POINT = range(1, 12)
ORB, STAR, ALLY = 12, 13, 14
KIND_SLOTS = 16
ZONE_SLOTS = 8
CARD_KINDS = (HAND_CARD, PILE_RECORD, OPTION, OPTION_MEMBER)

# 实体记录里各字段的位置：种类、词表编号、所在区域、归属、辅助编号，然后是 15 个数值。
_KIND, _ID, _ZONE, _OWNER, _AUX = range(5)
_VALUE = 5
# 牌的公开实例状态的数值下标。
_CARD_COST, _CARD_COSTS_X, _CARD_UPGRADE, _CARD_ENCHANT_AMOUNT, _CARD_AFFLICTION, _CARD_AFFLICTION_AMOUNT = range(6)
# 牌面上数值变量相对内容表里同一张卡、同一升级级数的差：伤害变量、格挡变量、其余数值变量之和。
_CARD_DAMAGE_CHANGE, _CARD_BLOCK_CHANGE, _CARD_OTHER_CHANGE = 12, 13, 14
_COUNT = 6  # 牌堆记录和选项成员的张数
_MAP_ROW, _MAP_CURRENT, _MAP_CHILDREN = 0, 3, 4
MAP_COLUMNS = 7

# 全局字段的下标。
GLOBAL_OCCASION = 1
GLOBAL_ASCENSION = 2
GLOBAL_IN_COMBAT = 7
GLOBAL_SELECTION_PURPOSE = 16
ASCENSION_SWITCHES = 10
CATEGORY_SLOTS = 16  # 决策场合、选来做什么、候选动作类别各自的嵌入表行数

# 候选动作的字段：类别、两个指针、3 个数值。
_CANDIDATE_CATEGORY = 0
_CANDIDATE_POINTERS = slice(1, 3)


@dataclass(frozen=True)
class NumberField:
    """一个数值列：名字、归哪一族、每种记录从哪个字段取，以及哨兵值和取第几位。

    sources 的键是记录的种类（全局字段和候选动作只有一种，记 0），值是这条数据里的字段下标。
    """

    name: str
    encoding: str
    sources: dict[int, int]
    sentinel: int | None = None
    bit: int | None = None


@dataclass(frozen=True)
class IdField:
    """一格辅助编号：名字和每种记录从哪个字段取。"""

    name: str
    sources: dict[int, int]


def _values(kinds: Sequence[int], value_index: int) -> dict[int, int]:
    return {kind: _VALUE + value_index for kind in kinds}


ENTITY_NUMBERS: tuple[NumberField, ...] = (
    NumberField("生命", LARGE, {PLAYER: _VALUE + 0, ENEMY: _VALUE + 0}),
    NumberField("最大生命", LARGE, {PLAYER: _VALUE + 1, ENEMY: _VALUE + 1}),
    NumberField("格挡", LARGE, {PLAYER: _VALUE + 4, ENEMY: _VALUE + 2}),
    NumberField("金币", LARGE, _values((PLAYER,), 2)),
    NumberField("药水栏格数", SMALL, _values((PLAYER,), 3)),
    NumberField("能量", SMALL, _values((PLAYER,), 5)),
    NumberField("最大能量", SMALL, _values((PLAYER,), 6)),
    NumberField("本回合受到玩家有力攻击的次数", SMALL, _values((ENEMY,), 6)),
    NumberField("意图的单次伤害", LARGE, _values((INTENT,), 0)),
    NumberField("意图的次数", LARGE, _values((INTENT,), 1)),
    NumberField("能力显示的层数", SMALL, _values((POWER,), 0)),
    NumberField("费用", SMALL, _values(CARD_KINDS, _CARD_COST), sentinel=-1),
    NumberField("是否 X 费", SWITCH, _values(CARD_KINDS, _CARD_COSTS_X)),
    NumberField("升级级数", SMALL, _values(CARD_KINDS, _CARD_UPGRADE)),
    NumberField("附魔的数量", SMALL, _values(CARD_KINDS, _CARD_ENCHANT_AMOUNT)),
    NumberField("苦恼的数量", SMALL, _values(CARD_KINDS, _CARD_AFFLICTION_AMOUNT)),
    NumberField("牌面伤害的变化", LARGE, _values(CARD_KINDS, _CARD_DAMAGE_CHANGE)),
    NumberField("牌面格挡的变化", LARGE, _values(CARD_KINDS, _CARD_BLOCK_CHANGE)),
    NumberField("牌面其余数值的变化", SMALL, _values(CARD_KINDS, _CARD_OTHER_CHANGE)),
    NumberField("此刻能否打出", SWITCH, _values((HAND_CARD,), 6)),
    NumberField("计入修正后的伤害", LARGE, _values((HAND_CARD,), 7)),
    NumberField("计入修正后的格挡", LARGE, _values((HAND_CARD,), 8)),
    NumberField("是否已选", SWITCH, _values((HAND_CARD, OPTION), 9)),
    NumberField("本回合打出过", SWITCH, {HAND_CARD: _VALUE + 10, PILE_RECORD: _VALUE + 7}),
    NumberField("张数", SMALL, _values((PILE_RECORD, OPTION_MEMBER), _COUNT)),
    NumberField("其中已选的张数", SMALL, _values((PILE_RECORD,), 9)),
    NumberField("是否显示计数", SWITCH, _values((RELIC,), 0)),
    NumberField("显示的计数", SMALL, _values((RELIC,), 1)),
    NumberField("药水在第几格", SMALL, _values((POTION,), 0)),
    NumberField("金额", LARGE, _values((OPTION,), 6)),
    NumberField("是否锁住", SWITCH, _values((OPTION,), 7)),
    NumberField("声明的伤害", LARGE, _values((OPTION,), 8)),
    NumberField("声明的最大生命损失", LARGE, _values((OPTION,), 10)),
    NumberField("行", SMALL, _values((MAP_POINT,), _MAP_ROW)),
    NumberField("列", SMALL, _values((MAP_POINT,), 1)),
    NumberField("是否走过", SWITCH, _values((MAP_POINT,), 2)),
    NumberField("是否当前位置", SWITCH, _values((MAP_POINT,), _MAP_CURRENT)),
    *(
        NumberField(f"下一行第 {column} 列有子节点", SWITCH, _values((MAP_POINT,), _MAP_CHILDREN), bit=column)
        for column in range(MAP_COLUMNS)
    ),
)

ENTITY_IDS: tuple[IdField, ...] = (
    IdField("记录的辅助编号（附魔或事件）", {kind: _AUX for kind in range(1, KIND_SLOTS)}),
    IdField("苦恼", _values(CARD_KINDS, _CARD_AFFLICTION)),
    IdField("最近第 1 招", _values((ENEMY,), 3)),
    IdField("最近第 2 招", _values((ENEMY,), 4)),
    IdField("最近第 3 招", _values((ENEMY,), 5)),
    IdField("点名的遗物", _values((OPTION,), 11)),
)

# 主编号按升级级数查静态表示；只有牌有级数。
_LEVEL_SOURCES = _values(CARD_KINDS, _CARD_UPGRADE)

GLOBAL_NUMBERS: tuple[NumberField, ...] = tuple(
    NumberField(name, encoding, {0: index})
    for name, encoding, index in (
        ("第几幕", SMALL, 3),
        ("整局的层数", SMALL, 4),
        ("本幕的层数", SMALL, 5),
        ("是不是在战斗中", SWITCH, GLOBAL_IN_COMBAT),
        ("回合数", SMALL, 8),
        ("本回合已打出的攻击牌", SMALL, 9),
        ("本回合已打出的技能牌", SMALL, 10),
        ("本回合已打出的能力牌", SMALL, 11),
        ("本场已打出的牌", SMALL, 12),
        ("敌人意图伤害合计", LARGE, 13),
        ("意图伤害合计减玩家格挡", LARGE, 14),
        ("最少选几张", SMALL, 17),
        ("最多选几张", SMALL, 18),
        ("已选几张", SMALL, 19),
        ("溢出标志", SWITCH, 20),
        ("本回合已打出的牌", SMALL, 27),
        ("本回合消耗的牌", SMALL, 28),
        ("本场打出时带虚无的牌", SMALL, 29),
        ("本回合花掉的能量", SMALL, 30),
        ("本回合抽到的状态牌", SMALL, 31),
        ("本回合掉血的次数", SMALL, 32),
        ("本场掉血的次数", SMALL, 33),
        ("本回合施加 Doom 的次数", SMALL, 34),
    )
)

GLOBAL_IDS: tuple[IdField, ...] = (
    IdField("本幕 Boss 遭遇", {0: 6}),
    IdField("选牌由谁触发", {0: 15}),
    IdField("本回合最后打出的攻击牌", {0: 35}),
)

CANDIDATE_NUMBERS: tuple[NumberField, ...] = tuple(
    NumberField(f"候选动作的数值 {index}", LARGE, {0: 3 + index}) for index in range(3)
)

# 池化槽的种类。0 表示不汇进池化槽。
POOL_DRAW, POOL_DISCARD, POOL_EXHAUST, POOL_PLAY, POOL_DECK, POOL_RELIC, POOL_MAP = range(1, 8)
POOL_TYPES = 7
# 每种帧有哪几个池化槽、按什么顺序排在全局槽之后。空的也照留。
COMBAT_POOLS = (POOL_DRAW, POOL_DISCARD, POOL_EXHAUST, POOL_PLAY, POOL_RELIC)
OTHER_POOLS = (POOL_DECK, POOL_RELIC, POOL_MAP)
MAX_POOL_SLOTS = max(len(COMBAT_POOLS), len(OTHER_POOLS))
# 牌堆记录按所在区域归池化槽：2 抽牌堆，3 弃牌堆，4 消耗堆，5 牌组，6 正在打出。
_POOL_BY_ZONE = {2: POOL_DRAW, 3: POOL_DISCARD, 4: POOL_EXHAUST, 5: POOL_DECK, 6: POOL_PLAY}

# 始终逐条过注意力的记录；汇进所属记录的槽的记录；平时汇进池化槽、被指到才展开的记录。
ALWAYS_ATTENDS = (PLAYER, ENEMY, HAND_CARD, POTION, OPTION, ORB, STAR, ALLY)
MERGES_INTO_OWNER = (INTENT, POWER, OPTION_MEMBER)
EXPANDS_WHEN_POINTED = (PILE_RECORD, RELIC, MAP_POINT)


def fallback_length(entity_limit: int) -> int:
    """保底档：实体记录条数上限加池化槽个数加全局槽，任何帧都放得下。"""
    return entity_limit + MAX_POOL_SLOTS + 1


class RawBatch(NamedTuple):
    """一批帧的原始整数。实体记录和候选动作已补齐或截到同一长度；公开奖励事实不进网络，不在这里。"""

    globals: torch.Tensor  # (行数, 40) int32
    entities: torch.Tensor  # (行数, 实体记录长度, 20) int32
    candidates: torch.Tensor  # (行数, 候选动作长度, 8) int32

    def to(self, device: torch.device | str) -> RawBatch:
        return RawBatch(*(tensor.to(device, non_blocking=True) for tensor in self))


def raw_batch(
    payloads: Sequence[bytes],
    entity_limit: int,
    candidate_limit: int,
    *,
    entity_length: int | None = None,
    candidate_length: int | None = None,
    rows: int | None = None,
) -> RawBatch:
    """把一组帧的载荷拼成一批。

    entity_length、candidate_length 不给时取这几帧里的最大条数（学习端的小批），给了就补到或截到这个长度
    （采样端给帧的上限）。截掉的部分不能有记录或候选动作。rows 给了就用全零的帧补到这么多行。
    """
    frame_ints = (
        GLOBAL_FIELD_COUNT + FACT_SLOT_COUNT * FACT_FIELD_COUNT + entity_limit * ENTITY_FIELD_COUNT + candidate_limit * CANDIDATE_FIELD_COUNT
    )
    count = len(payloads)
    if any(len(payload) != 4 * frame_ints for payload in payloads):
        raise ValueError(f"帧的长度应为 {4 * frame_ints} 字节")
    data = torch.frombuffer(bytearray(b"".join(payloads)), dtype=torch.int32).view(count, frame_ints)
    entity_base = GLOBAL_FIELD_COUNT + FACT_SLOT_COUNT * FACT_FIELD_COUNT
    candidate_base = entity_base + entity_limit * ENTITY_FIELD_COUNT
    globals_ = data[:, :GLOBAL_FIELD_COUNT]
    entity_counts = globals_[:, GLOBAL_ENTITY_COUNT]
    candidate_counts = globals_[:, GLOBAL_CANDIDATE_COUNT]
    if entity_length is None:
        entity_length = max(1, int(entity_counts.max())) if count else 1
    if candidate_length is None:
        candidate_length = max(1, int(candidate_counts.max())) if count else 1
    if count and (int(entity_counts.max()) > entity_length or int(candidate_counts.max()) > candidate_length):
        raise ValueError("帧里的实体记录或候选动作比给的长度多")
    entities = data[:, entity_base:candidate_base].view(count, entity_limit, ENTITY_FIELD_COUNT)
    candidates = data[:, candidate_base:].view(count, candidate_limit, CANDIDATE_FIELD_COUNT)
    total = count if rows is None else rows
    if total < count:
        raise ValueError(f"{count} 帧放不进 {rows} 行")
    batch = RawBatch(
        torch.zeros(total, GLOBAL_FIELD_COUNT, dtype=torch.int32),
        torch.zeros(total, entity_length, ENTITY_FIELD_COUNT, dtype=torch.int32),
        torch.zeros(total, candidate_length, CANDIDATE_FIELD_COUNT, dtype=torch.int32),
    )
    batch.globals[:count] = globals_
    kept_entities = min(entity_length, entity_limit)
    kept_candidates = min(candidate_length, candidate_limit)
    batch.entities[:count, :kept_entities] = entities[:, :kept_entities]
    batch.candidates[:count, :kept_candidates] = candidates[:, :kept_candidates]
    return batch


def player_hp_ratio(batch: RawBatch) -> torch.Tensor:
    """每一帧玩家记录的生命占最大生命的比例 (行,) float32。每一帧恰有一条玩家记录。"""
    entities = batch.entities
    player = entities[..., _KIND] == PLAYER
    hp = torch.where(player, entities[..., _VALUE + 0], 0).sum(dim=1)
    max_hp = torch.where(player, entities[..., _VALUE + 1], 0).sum(dim=1)
    return hp.float() / max_hp.float()


class SlotPlan(NamedTuple):
    """一批帧压缩成注意力序列时的安排。序列是：全局槽、这种帧的池化槽、逐条过注意力的记录（按帧里的顺序）。"""

    record_slot: torch.Tensor  # (行, 记录) long，这条记录自己的槽在序列里的位置；不逐条过注意力是 -1
    record_target: torch.Tensor  # (行, 记录) long，记录嵌入加进哪个位置：自己的槽或所归属记录的槽；都不是是 -1
    record_weight: torch.Tensor  # (行, 记录) float32
    pool_type: torch.Tensor  # (行, 记录) long，汇进哪种池化槽，0 表示不汇
    pool_weight: torch.Tensor  # (行, 记录) float32
    pool_position: torch.Tensor  # (行, 1 + 池化槽种类) long，每种池化槽在序列里的位置；这种帧没有的是 -1
    attention_count: torch.Tensor  # (行,) long，过注意力的条数
    candidate_valid: torch.Tensor  # (行, 候选动作) bool
    pointer_slot: torch.Tensor  # (行, 候选动作, 2) long，指针所指记录自己的槽；没有指针是 -1
    in_combat: torch.Tensor  # (行,) bool


class EntityInputs(NamedTuple):
    kind: torch.Tensor  # (行, 记录) long
    zone: torch.Tensor
    owner_kind: torch.Tensor  # 所归属记录的种类，没有归属是 0
    main_id: torch.Tensor
    level: torch.Tensor  # 主编号查静态表示用的升级级数，没截到表的范围
    ids: torch.Tensor  # (行, 记录, 辅助编号格数) long
    numbers: torch.Tensor  # (行, 记录, 3 × 数值列数) float32


class GlobalInputs(NamedTuple):
    numbers: torch.Tensor  # (行, 3 × 数值列数 + 进阶开关) float32
    occasion: torch.Tensor  # (行,) long
    purpose: torch.Tensor  # (行,) long
    ids: torch.Tensor  # (行, 格数) long


class CandidateInputs(NamedTuple):
    category: torch.Tensor  # (行, 候选动作) long
    numbers: torch.Tensor  # (行, 候选动作, 3 × 数值列数) float32


def _lookup(kinds: Sequence[int], size: int = KIND_SLOTS, value: int | bool = True, default: int | bool = False, dtype=torch.bool) -> torch.Tensor:
    table = torch.full((size,), default, dtype=dtype)
    table[list(kinds)] = value
    return table


class FrameEncoder(nn.Module):
    """按上面几张表把原始帧变成网络的输入。没有参数，只有查表用的常量；形状只由批的形状决定。"""

    def __init__(self) -> None:
        super().__init__()
        self._register_numbers("entity", ENTITY_NUMBERS, KIND_SLOTS)
        self._register_numbers("global", GLOBAL_NUMBERS, 1)
        self._register_numbers("candidate", CANDIDATE_NUMBERS, 1)
        self._register_ids("entity", ENTITY_IDS, KIND_SLOTS)
        self._register_ids("global", GLOBAL_IDS, 1)
        level_source = torch.full((KIND_SLOTS,), -1, dtype=torch.long)
        for kind, field in _LEVEL_SOURCES.items():
            level_source[kind] = field
        self.register_buffer("level_source", level_source, persistent=False)
        self.register_buffer("always_attends", _lookup(ALWAYS_ATTENDS), persistent=False)
        self.register_buffer("merges_into_owner", _lookup(MERGES_INTO_OWNER), persistent=False)
        self.register_buffer("expands_when_pointed", _lookup(EXPANDS_WHEN_POINTED), persistent=False)
        pool_by_kind = torch.zeros(KIND_SLOTS, dtype=torch.long)
        pool_by_kind[RELIC] = POOL_RELIC
        pool_by_kind[MAP_POINT] = POOL_MAP
        self.register_buffer("pool_by_kind", pool_by_kind, persistent=False)
        pool_by_zone = torch.zeros(ZONE_SLOTS, dtype=torch.long)
        for zone, pool in _POOL_BY_ZONE.items():
            pool_by_zone[zone] = pool
        self.register_buffer("pool_by_zone", pool_by_zone, persistent=False)
        positions = torch.full((2, 1 + POOL_TYPES), -1, dtype=torch.long)
        for row, pools in ((0, OTHER_POOLS), (1, COMBAT_POOLS)):
            for position, pool in enumerate(pools, start=1):
                positions[row, pool] = position
        self.register_buffer("pool_positions", positions, persistent=False)
        self.register_buffer("pool_slot_counts", torch.tensor([len(OTHER_POOLS), len(COMBAT_POOLS)]), persistent=False)

    def _register_numbers(self, prefix: str, fields: Sequence[NumberField], kinds: int) -> None:
        source = torch.full((kinds, len(fields)), -1, dtype=torch.long)
        for column, field in enumerate(fields):
            for kind, index in field.sources.items():
                source[kind, column] = index
        self.register_buffer(f"{prefix}_number_source", source, persistent=False)
        self.register_buffer(f"{prefix}_divisor", torch.tensor([DIVISORS[field.encoding] for field in fields]), persistent=False)
        self.register_buffer(f"{prefix}_with_log", torch.tensor([field.encoding != SWITCH for field in fields]), persistent=False)
        self.register_buffer(f"{prefix}_has_sentinel", torch.tensor([field.sentinel is not None for field in fields]), persistent=False)
        self.register_buffer(f"{prefix}_sentinel", torch.tensor([field.sentinel or 0 for field in fields]), persistent=False)
        self.register_buffer(f"{prefix}_bit", torch.tensor([-1 if field.bit is None else field.bit for field in fields]), persistent=False)

    def _register_ids(self, prefix: str, fields: Sequence[IdField], kinds: int) -> None:
        source = torch.full((kinds, len(fields)), -1, dtype=torch.long)
        for column, field in enumerate(fields):
            for kind, index in field.sources.items():
                source[kind, column] = index
        self.register_buffer(f"{prefix}_id_source", source, persistent=False)

    def _numbers(self, prefix: str, fields: torch.Tensor, kinds: torch.Tensor) -> torch.Tensor:
        """每个数值列三个数：线性那一份、对数那一份、"没有值或是哨兵"的开关。哨兵和没有值时前两份是 0。"""
        source = getattr(self, f"{prefix}_number_source")[kinds]
        present = source >= 0
        raw = torch.gather(fields, -1, source.clamp(min=0)).long()
        special = present & ((raw == ABSENT) | (getattr(self, f"{prefix}_has_sentinel") & (raw == getattr(self, f"{prefix}_sentinel"))))
        bit = getattr(self, f"{prefix}_bit")
        raw = torch.where(bit >= 0, (raw >> bit.clamp(min=0)) & 1, raw)
        value = torch.where(present & ~special, raw, 0).float()
        linear = linear_part(value, getattr(self, f"{prefix}_divisor"))
        log = torch.where(getattr(self, f"{prefix}_with_log"), log_part(value), 0.0)
        return torch.stack((linear, log, special.float()), dim=-1).flatten(-2)

    def _ids(self, prefix: str, fields: torch.Tensor, kinds: torch.Tensor) -> torch.Tensor:
        source = getattr(self, f"{prefix}_id_source")[kinds]
        raw = torch.gather(fields, -1, source.clamp(min=0)).long()
        return torch.where((source >= 0) & (raw > 0), raw, 0)

    def entity_inputs(self, batch: RawBatch) -> EntityInputs:
        entities = batch.entities
        kind = entities[..., _KIND].long()
        owner = entities[..., _OWNER].long()
        owner_ok = (owner >= 0) & (owner < entities.shape[1])
        owner_kind = torch.where(owner_ok, torch.gather(kind, 1, owner.clamp(0, entities.shape[1] - 1)), 0)
        level_source = self.level_source[kind]
        level = torch.gather(entities, -1, level_source.clamp(min=0)[..., None]).squeeze(-1).long()
        level = torch.where((level_source >= 0) & (level > 0), level, 0)
        return EntityInputs(
            kind=kind,
            zone=entities[..., _ZONE].long(),
            owner_kind=owner_kind,
            main_id=entities[..., _ID].long(),
            level=level,
            ids=self._ids("entity", entities, kind),
            numbers=self._numbers("entity", entities, kind),
        )

    def global_inputs(self, batch: RawBatch) -> GlobalInputs:
        globals_ = batch.globals
        rows = torch.zeros(globals_.shape[0], dtype=torch.long, device=globals_.device)
        ascension = globals_[:, GLOBAL_ASCENSION, None]
        steps = torch.arange(1, ASCENSION_SWITCHES + 1, device=globals_.device)
        return GlobalInputs(
            numbers=torch.cat((self._numbers("global", globals_, rows), (ascension >= steps).float()), dim=-1),
            occasion=globals_[:, GLOBAL_OCCASION].long(),
            purpose=globals_[:, GLOBAL_SELECTION_PURPOSE].long(),
            ids=self._ids("global", globals_, rows),
        )

    def candidate_inputs(self, batch: RawBatch) -> CandidateInputs:
        candidates = batch.candidates
        rows = torch.zeros(candidates.shape[:2], dtype=torch.long, device=candidates.device)
        return CandidateInputs(
            category=candidates[..., _CANDIDATE_CATEGORY].long(),
            numbers=self._numbers("candidate", candidates, rows),
        )

    def plan(self, batch: RawBatch) -> SlotPlan:
        globals_, entities, candidates = batch
        rows, records, _ = entities.shape
        width = candidates.shape[1]
        device = entities.device
        index = torch.arange(records, device=device)
        kind = entities[..., _KIND].long()
        valid = (index < globals_[:, GLOBAL_ENTITY_COUNT, None]) & (kind != 0)
        candidate_valid = torch.arange(width, device=device) < globals_[:, GLOBAL_CANDIDATE_COUNT, None]
        pointer = torch.where(candidate_valid[..., None], candidates[..., _CANDIDATE_POINTERS].long(), -1)
        flat_pointer = pointer.view(rows, 2 * width)
        pointed = (flat_pointer[:, None, :] == index[None, :, None]).any(-1) & valid
        in_combat = globals_[:, GLOBAL_IN_COMBAT] != 0

        # 行号小于当前位置的地图点不进网络；被指到的不丢。
        is_map = valid & (kind == MAP_POINT)
        row = entities[..., _VALUE + _MAP_ROW].long()
        current = is_map & (entities[..., _VALUE + _MAP_CURRENT] == 1)
        current_row = torch.where(current, row, -1).amax(dim=1)
        kept = valid & ~(is_map & (row < current_row[:, None]) & ~pointed)

        # 有候选动作指向地图点的帧，留下的地图点全体逐条；被池化的其他记录只在被指到时展开。
        pointed_kind = torch.gather(kind, 1, flat_pointer.clamp(min=0)).view(rows, width, 2)
        route = ((pointer >= 0) & (pointed_kind == MAP_POINT)).flatten(1).any(1)
        attend = kept & (self.always_attends[kind] | (self.expands_when_pointed[kind] & pointed) | (is_map & route[:, None]))

        pool_slots = self.pool_slot_counts[in_combat.long()]
        pool_position = self.pool_positions[in_combat.long()]
        rank = attend.long().cumsum(dim=1) - 1
        record_slot = torch.where(attend, 1 + pool_slots[:, None] + rank, -1)
        attention_count = 1 + pool_slots + attend.long().sum(dim=1)

        # 池化槽：牌堆记录按所在区域，遗物和地图点各一个；被展开的照旧汇进来。
        count = entities[..., _VALUE + _COUNT].float()
        pool_type = torch.where(kind == PILE_RECORD, self.pool_by_zone[entities[..., _ZONE].long()], self.pool_by_kind[kind])
        pool_type = torch.where(kept & (torch.gather(pool_position, 1, pool_type) >= 0), pool_type, 0)
        pool_weight = torch.where(kind == PILE_RECORD, count, 1.0) * (pool_type > 0)

        # 能力和意图汇进所属生物的槽，选项成员按张数汇进所属选项的槽。
        owner = entities[..., _OWNER].long()
        owner_ok = (owner >= 0) & (owner < records)
        owner_slot = torch.gather(record_slot, 1, owner.clamp(0, records - 1))
        merged = kept & self.merges_into_owner[kind] & owner_ok & (owner_slot >= 0)
        record_target = torch.where(attend, record_slot, torch.where(merged, owner_slot, -1))
        merge_weight = torch.where(kind == OPTION_MEMBER, count, 1.0)
        record_weight = torch.where(attend, 1.0, torch.where(merged, merge_weight, 0.0))

        pointer_slot = torch.gather(record_slot, 1, flat_pointer.clamp(min=0)).view(rows, width, 2)
        pointer_slot = torch.where(pointer >= 0, pointer_slot, -1)
        return SlotPlan(
            record_slot=record_slot,
            record_target=record_target,
            record_weight=record_weight,
            pool_type=pool_type,
            pool_weight=pool_weight,
            pool_position=pool_position,
            attention_count=attention_count,
            candidate_valid=candidate_valid,
            pointer_slot=pointer_slot,
            in_combat=in_combat,
        )

    def expanded(self, batch: RawBatch) -> torch.Tensor:
        """每一帧有没有展开 (行,) bool：有效的候选动作里有指向地图点、牌堆记录或遗物的。

        选路线的帧和从牌堆里挑牌的帧都在这一组；与 plan 里"被指到才逐条过注意力"是同一条规则。
        """
        globals_, entities, candidates = batch
        valid = torch.arange(candidates.shape[1], device=candidates.device) < globals_[:, GLOBAL_CANDIDATE_COUNT, None]
        pointer = candidates[..., _CANDIDATE_POINTERS].long()
        pointed = valid[..., None] & (pointer >= 0)
        kind = entities[..., _KIND].long()
        pointed_kind = torch.gather(kind, 1, pointer.clamp(min=0).flatten(1)).view_as(pointer)
        return (pointed & self.expands_when_pointed[pointed_kind]).flatten(1).any(dim=1)

    def dangling(self, batch: RawBatch) -> torch.Tensor:
        """每一帧的指针有没有悬空 (行,) bool：有效的候选动作里有指针既不是 -1，也不是这一帧实际有的实体记录的下标
        （指到补齐位或小于 -1）。这样的帧不合协议，采样端不拿它抽动作。补齐的候选动作位上的指针不看。"""
        globals_, _, candidates = batch
        valid = torch.arange(candidates.shape[1], device=candidates.device) < globals_[:, GLOBAL_CANDIDATE_COUNT, None]
        pointer = candidates[..., _CANDIDATE_POINTERS]
        outside = (pointer < -1) | (pointer >= globals_[:, GLOBAL_ENTITY_COUNT, None, None])
        return (valid[..., None] & outside).flatten(1).any(dim=1)
