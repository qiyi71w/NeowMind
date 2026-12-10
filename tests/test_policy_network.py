"""网络前向：手造的帧和编造的小词表、内容表（不含游戏内容），在输入、压缩、指针、两档长度、权重文件这些边界上断言。

最后两项要显卡；对着真的宿主跑的那一项另要构建好的宿主和 NEOWMIND_GAME_DIR。
"""

import json
import math
import os
import struct
import tempfile
from pathlib import Path

import pytest
import torch

from neowmind import network_inputs as inputs
from neowmind.host_protocol import ABSENT, HostListener, Step
from neowmind.network_inputs import (
    ENTITY_NUMBERS,
    GLOBAL_NUMBERS,
    build_static_inputs,
    raw_batch,
)
from neowmind.policy_network import (
    IN_COMBAT,
    OUT_OF_COMBAT,
    PolicyNetwork,
    SamplingForward,
    WeightsMismatch,
    learner_forward,
    load_weights,
    save_weights,
)
from neowmind.random_runs import character_id, generate_seeds

REPO_ROOT = Path(__file__).resolve().parents[1]
HOST_BINARY = REPO_ROOT / "host" / "NeowMind.Host" / "bin" / "Release" / "net9.0" / "linux-x64" / "neowmind-host"

ENTITY_LIMIT = 24
CANDIDATE_LIMIT = 16

# 编造的词表：第 i 行的编号是 i + 2。
VOCABULARY_NAMES = [
    "model:CARD.ALPHA",  # 2，能升级：费用 2 → 1，伤害 6 → 9
    "model:CARD.BETA",  # 3，不能升级，点名 POWER.BUFF
    "model:CARD.MOCK_GAMMA",  # 4，Mock：照样有行，不计入"至少两个官方模型"
    "model:CHARACTER.HERO",  # 5，没有行
    "model:ENCHANTMENT.SHINY",  # 6，没有行
    "model:MONSTER.FOE",  # 7
    "model:POWER.BUFF",  # 8
    "model:RELIC.TRINKET",  # 9，点名 CARD.ALPHA
    "enum:CardType.Attack",  # 10
    "enum:CardType.Skill",  # 11
    "enum:IntentType.Attack",  # 12
    "enum:MapPointType.Monster",  # 13
    "enum:PowerType.Buff",  # 14
    "event_option:SOME_EVENT.LEAVE",  # 15
    "monster_move:FOE.HIT",  # 16
    "model:CARD_POOL.RED",  # 17
    "model:CARD_POOL.GREY",  # 18
]
ALPHA, BETA, GAMMA, HERO, SHINY, FOE, BUFF, TRINKET = range(2, 10)
ATTACK_TYPE, SKILL_TYPE, INTENT_ATTACK, MAP_MONSTER, POWER_BUFF_TYPE, LEAVE, FOE_HIT = range(10, 17)
RED_POOL, GREY_POOL = 17, 18


def card_level(cost: int, variables: list[dict]) -> dict:
    return {"cost": cost, "costs_x": False, "star_cost": -1, "star_costs_x": False, "keywords": [], "vars": variables}


def damage(value: int) -> dict:
    return {"name": "Damage", "type": "DamageVar", "value": value}


CONTENT_ROWS = {
    ALPHA: {
        "kind": "card",
        "type": ATTACK_TYPE,
        "pool": RED_POOL,
        "max_upgrade_level": 1,
        "gains_block": False,
        "tags": [],
        "levels": [card_level(2, [damage(6)]), card_level(1, [damage(9)])],
        "commands": ["Cmd.Hit", "Cmd.Solo"],
        "hooks": ["OnPlay"],
        "names": [],
    },
    BETA: {
        "kind": "card",
        "type": SKILL_TYPE,
        "pool": GREY_POOL,
        "max_upgrade_level": 0,
        "gains_block": True,
        "tags": [],
        "levels": [card_level(1, [{"name": "Block", "type": "BlockVar", "value": 5}, {"name": "Odd", "type": "OddVar", "value": 3}])],
        "commands": ["Cmd.Hit"],
        "hooks": ["OnPlay"],
        "names": [BUFF],
    },
    GAMMA: {
        "kind": "card",
        "type": ATTACK_TYPE,
        "pool": RED_POOL,
        "max_upgrade_level": 0,
        "gains_block": False,
        "tags": [],
        "levels": [card_level(0, [damage(1)])],
        "commands": ["Cmd.Solo"],
        "hooks": [],
        "names": [],
    },
    FOE: {"kind": "monster", "min_initial_hp": 40, "max_initial_hp": 44},
    BUFF: {"kind": "power", "type": POWER_BUFF_TYPE, "allow_negative": False, "vars": [], "commands": ["Cmd.Hit"], "hooks": [], "names": []},
    TRINKET: {
        "kind": "relic",
        "is_stackable": False,
        "vars": [damage(3)],
        "commands": [],
        "hooks": ["OnPlay"],
        "names": [ALPHA],
    },
}


def tables(rows: dict[int, dict] = CONTENT_ROWS, names: list[str] = VOCABULARY_NAMES) -> tuple[bytes, bytes]:
    vocabulary = "".join(f"{name}\n" for name in names).encode()
    content = "".join(json.dumps(rows.get(index + 2, {})) + "\n" for index in range(len(names))).encode()
    return vocabulary, content


STATIC = build_static_inputs(*tables())


def feature(static: inputs.StaticInputs, vocabulary_id: int, level: int, column: str) -> tuple[float, ...]:
    """内容表某一列在特征行里的一份或两份。"""
    offset = 0
    for name, encoding in static.columns:
        width = 1 if encoding == inputs.SWITCH else 2
        if name == column:
            return tuple(static.row_features[vocabulary_id, level, offset : offset + width].tolist())
        offset += width
    raise KeyError(column)


class Frame:
    """按帧的布局手造一帧。"""

    def __init__(self, *, occasion: int, in_combat: bool, ascension: int = 10) -> None:
        self.globals = [0] * 40
        self.globals[1] = occasion
        self.globals[2] = ascension
        self.globals[7] = int(in_combat)
        self.entities: list[list[int]] = []
        self.candidates: list[list[int]] = []

    def entity(self, kind: int, vocabulary_id: int, *, zone: int = 0, owner: int = -1, aux: int = 0, values: dict[int, int] | None = None) -> int:
        row = [kind, vocabulary_id, zone, owner, aux] + [0] * 15
        for index, value in (values or {}).items():
            row[5 + index] = value
        self.entities.append(row)
        return len(self.entities) - 1

    def card(self, kind: int, vocabulary_id: int, *, zone: int, cost: int, upgrade: int = 0, count: int = 1, owner: int = -1) -> int:
        values = {0: cost, 1: 0, 2: upgrade, 3: 0, 4: 0, 5: 0}
        if kind in (inputs.PILE_RECORD, inputs.OPTION_MEMBER):
            values[6] = count
        return self.entity(kind, vocabulary_id, zone=zone, owner=owner, values=values)

    def candidate(self, category: int, first: int = -1, second: int = -1, value: int = ABSENT) -> int:
        self.candidates.append([category, first, second, value, ABSENT, ABSENT, 0, 0])
        return len(self.candidates) - 1

    def payload(self) -> bytes:
        self.globals[21] = len(self.entities)
        self.globals[22] = len(self.candidates)
        self.globals[23] = len(self.entities)
        self.globals[24] = len(self.candidates)
        ints = list(self.globals) + [0] * 24
        for index in range(ENTITY_LIMIT):
            ints += self.entities[index] if index < len(self.entities) else [0] * 20
        for index in range(CANDIDATE_LIMIT):
            ints += self.candidates[index] if index < len(self.candidates) else [0] * 8
        return struct.pack(f"<{len(ints)}i", *ints)


def batch_of(*frames: Frame, full: bool = False):
    lengths = {"entity_length": ENTITY_LIMIT, "candidate_length": CANDIDATE_LIMIT} if full else {}
    return raw_batch([frame.payload() for frame in frames], ENTITY_LIMIT, CANDIDATE_LIMIT, **lengths)


def combat_frame() -> tuple[Frame, dict[str, int]]:
    """战斗中出牌：玩家带一个能力，敌人带一个意图和一个能力；手牌两张；抽牌堆、弃牌堆各一条记录；一件遗物。"""
    frame = Frame(occasion=1, in_combat=True)
    at = {}
    at["player"] = frame.entity(inputs.PLAYER, HERO, values={0: 70, 1: 80, 2: 99, 3: 3, 4: 5, 5: 3, 6: 3})
    at["enemy"] = frame.entity(inputs.ENEMY, FOE, values={0: 42, 1: 44, 2: 0, 3: FOE_HIT, 4: 0, 5: 0, 6: 0})
    at["intent"] = frame.entity(inputs.INTENT, INTENT_ATTACK, owner=at["enemy"], values={0: 11, 1: 3})
    at["player_power"] = frame.entity(inputs.POWER, BUFF, owner=at["player"], values={0: 2})
    at["enemy_power"] = frame.entity(inputs.POWER, BUFF, owner=at["enemy"], values={0: 1})
    at["hand_alpha"] = frame.card(inputs.HAND_CARD, ALPHA, zone=1, cost=2)
    at["hand_beta"] = frame.card(inputs.HAND_CARD, BETA, zone=1, cost=1)
    at["draw"] = frame.card(inputs.PILE_RECORD, ALPHA, zone=2, cost=2, count=3)
    at["discard"] = frame.card(inputs.PILE_RECORD, BETA, zone=3, cost=1, count=2)
    at["relic"] = frame.entity(inputs.RELIC, TRINKET, values={0: 0, 1: ABSENT})
    frame.candidate(2)  # 结束回合
    frame.candidate(1, at["hand_alpha"], at["enemy"], value=6)
    frame.candidate(1, at["hand_beta"])
    return frame, at


def network(size: str = "128x4", seed: int = 0, static: inputs.StaticInputs = STATIC) -> PolicyNetwork:
    torch.manual_seed(seed)
    return PolicyNetwork(size, static).eval()


# ---------------------------------------------------------------------------
# 输入的变换
# ---------------------------------------------------------------------------


def number_column(fields, name: str) -> int:
    return [field.name for field in fields].index(name)


def test_numbers_get_a_clipped_linear_part_and_a_signed_log1p_part():
    frame, at = combat_frame()
    frame.entities[at["player"]][5 + 2] = 5000  # 金币，大数量一族：线性那一份截到 8
    frame.globals[14] = -20  # 意图伤害合计减格挡，可以为负
    batch = batch_of(frame)
    encoder = inputs.FrameEncoder()
    numbers = encoder.entity_inputs(batch).numbers[0, at["player"]].view(-1, 3)
    hp = numbers[number_column(ENTITY_NUMBERS, "生命")]
    assert hp.tolist() == pytest.approx([70 / 256, math.log1p(70), 0.0])
    gold = numbers[number_column(ENTITY_NUMBERS, "金币")]
    assert gold.tolist() == pytest.approx([8.0, math.log1p(5000), 0.0])
    slots = numbers[number_column(ENTITY_NUMBERS, "药水栏格数")]
    assert slots.tolist() == pytest.approx([3 / 16, math.log1p(3), 0.0])
    globals_ = encoder.global_inputs(batch).numbers[0, : 3 * len(GLOBAL_NUMBERS)].view(-1, 3)
    net = globals_[number_column(GLOBAL_NUMBERS, "意图伤害合计减玩家格挡")]
    assert net.tolist() == pytest.approx([-20 / 256, -math.log1p(20), 0.0])
    # 意图的次数是公开后果，和单次伤害一样归大数量一族。
    hits = encoder.entity_inputs(batch).numbers[0, at["intent"]].view(-1, 3)[number_column(ENTITY_NUMBERS, "意图的次数")]
    assert hits.tolist() == pytest.approx([3 / 256, math.log1p(3), 0.0])
    assert encoder.entity_inputs(batch).numbers.dtype == torch.float32


def test_sentinels_and_absent_values_become_switches_with_zero_numbers():
    frame = Frame(occasion=1, in_combat=True)
    frame.entity(inputs.PLAYER, HERO, values={4: ABSENT})
    unplayable = frame.card(inputs.HAND_CARD, ALPHA, zone=1, cost=-1)
    frame.candidate(2)
    frame.candidate(2)
    numbers = inputs.FrameEncoder().entity_inputs(batch_of(frame)).numbers[0]
    cost = numbers[unplayable].view(-1, 3)[number_column(ENTITY_NUMBERS, "费用")]
    assert cost.tolist() == [0.0, 0.0, 1.0]
    block = numbers[0].view(-1, 3)[number_column(ENTITY_NUMBERS, "格挡")]
    assert block.tolist() == [0.0, 0.0, 1.0]


def test_ascension_is_ten_at_least_k_switches():
    frames = []
    for ascension in (0, 3, 10):
        frame = Frame(occasion=3, in_combat=False, ascension=ascension)
        frame.entity(inputs.PLAYER, HERO)
        frames.append(frame)
    switches = inputs.FrameEncoder().global_inputs(batch_of(*frames)).numbers[:, -10:]
    assert switches.tolist() == [[0.0] * 10, [1.0] * 3 + [0.0] * 7, [1.0] * 10]


def test_step_index_and_bookkeeping_fields_do_not_reach_the_network():
    frame, _ = combat_frame()
    other, _ = combat_frame()
    other.globals[0] = 123  # 步序：网络看不到自己离步数上限还有多远
    other.globals[25] = 4  # 上一帧以来宿主自己走了几步
    net = network()
    scores, values, _ = learner_forward(net, batch_of(frame), fp16=False)
    other_scores, other_values, _ = learner_forward(net, batch_of(other), fp16=False)
    assert torch.equal(scores, other_scores) and torch.equal(values, other_values)


# ---------------------------------------------------------------------------
# 内容表的列
# ---------------------------------------------------------------------------


def test_signature_and_variable_columns_need_two_official_models():
    names = {name for name, _ in STATIC.columns}
    assert "command=Cmd.Hit" in names  # 三个官方模型
    assert "command=Cmd.Solo" not in names  # 一个官方模型加一个 Mock
    assert ("var=DamageVar:Damage", inputs.LARGE) in STATIC.columns
    assert "var=BlockVar:Block" not in names and "var=OddVar:Odd" not in names
    # 没单列的两个变量合成"其余变量个数"。
    assert feature(STATIC, BETA, 0, "var_other_count") == pytest.approx((2 / 16, math.log1p(2)))
    assert feature(STATIC, ALPHA, 0, "var_other_count") == (0.0, 0.0)


def test_constant_columns_are_dropped_and_static_attributes_stay():
    names = {name for name, _ in STATIC.columns}
    assert "allow_negative" not in names and "is_stackable" not in names and "costs_x" not in names
    assert {"gains_block", "kind=card", "kind=monster", f"type={VOCABULARY_NAMES[ATTACK_TYPE - 2]}"} <= names
    assert feature(STATIC, FOE, 0, "max_initial_hp") == pytest.approx((44 / 256, math.log1p(44)))
    assert feature(STATIC, ALPHA, 0, "star_cost=-1") == (1.0,)
    assert feature(STATIC, FOE, 0, "star_cost=-1") == (0.0,)


def test_each_upgrade_level_has_its_values_and_what_the_next_upgrade_changes():
    assert STATIC.upgrade_levels == 2
    assert feature(STATIC, ALPHA, 0, "cost") == pytest.approx((2 / 16, math.log1p(2)))
    assert feature(STATIC, ALPHA, 1, "cost") == pytest.approx((1 / 16, math.log1p(1)))
    assert feature(STATIC, ALPHA, 0, "delta:cost") == pytest.approx((-1 / 16, -math.log1p(1)))
    assert feature(STATIC, ALPHA, 0, "delta:var=DamageVar:Damage") == pytest.approx((3 / 256, math.log1p(3)))
    # 已到最高级、不能升级的牌、不是牌的编号：差值为零。
    assert feature(STATIC, ALPHA, 1, "delta:cost") == (0.0, 0.0)
    assert feature(STATIC, BETA, 1, "delta:cost") == (0.0, 0.0)
    assert feature(STATIC, BETA, 1, "cost") == feature(STATIC, BETA, 0, "cost")
    assert feature(STATIC, TRINKET, 0, "delta:var=DamageVar:Damage") == (0.0, 0.0)


def test_column_list_hash_follows_the_rules_not_the_row_values():
    assert STATIC.columns_sha256 == inputs.columns_sha256(STATIC.columns)
    changed_value = {**CONTENT_ROWS, FOE: {**CONTENT_ROWS[FOE], "max_initial_hp": 50}}
    assert build_static_inputs(*tables(changed_value)).columns_sha256 == STATIC.columns_sha256
    # 第二个官方模型用上 Cmd.Solo，它就单列，列清单的哈希跟着变。
    second_user = {**CONTENT_ROWS, BETA: {**CONTENT_ROWS[BETA], "commands": ["Cmd.Hit", "Cmd.Solo"]}}
    assert build_static_inputs(*tables(second_user)).columns_sha256 != STATIC.columns_sha256


def test_card_pool_does_not_reach_the_network():
    assert not any(name.startswith("pool=") for name, _ in STATIC.columns)
    moved = build_static_inputs(*tables({**CONTENT_ROWS, ALPHA: {**CONTENT_ROWS[ALPHA], "pool": GREY_POOL}}))
    assert moved.columns_sha256 == STATIC.columns_sha256
    assert torch.equal(moved.row_features, STATIC.row_features)


def test_unknown_content_table_key_is_refused():
    rows = {**CONTENT_ROWS, FOE: {**CONTENT_ROWS[FOE], "new_attribute": 3}}
    with pytest.raises(ValueError, match="new_attribute"):
        build_static_inputs(*tables(rows))


# ---------------------------------------------------------------------------
# 静态表示
# ---------------------------------------------------------------------------


def test_static_table_rows_for_padding_unknown_and_ids_without_content_rows():
    net = network()
    table = net.static_table().detach()
    no_row = net.row_flag.weight.detach()[0]
    assert torch.equal(table[0], torch.zeros_like(table[0]))
    for vocabulary_id in (1, HERO, INTENT_ATTACK, LEAVE, FOE_HIT):
        expected = net.id_embedding.weight.detach()[vocabulary_id] + no_row
        assert torch.allclose(table[vocabulary_id], expected[None].expand_as(table[vocabulary_id]), atol=1e-6)
    # 能升级的牌两级不同；不是牌的编号两级相同。
    assert not torch.allclose(table[ALPHA, 0], table[ALPHA, 1])
    assert torch.equal(table[FOE, 0], table[FOE, 1]) and torch.equal(table[TRINKET, 0], table[TRINKET, 1])
    # 按升级级数取的嵌入只加在牌上。
    with torch.no_grad():
        net.level_embedding.weight += 1.0
    moved = net.static_table().detach()
    assert not torch.allclose(moved[ALPHA], table[ALPHA]) and not torch.allclose(moved[BETA], table[BETA])
    for vocabulary_id in (0, 1, HERO, INTENT_ATTACK, LEAVE, FOE_HIT, FOE, BUFF, TRINKET):
        assert torch.equal(moved[vocabulary_id], table[vocabulary_id])


def test_named_entities_lend_only_their_id_embedding_one_level_deep():
    net = network()
    before = net.static_table().detach()
    with torch.no_grad():
        net.id_embedding.weight[BUFF] += 1.0
    after_id = net.static_table().detach()
    assert not torch.allclose(before[BETA], after_id[BETA])  # BETA 点名 BUFF
    assert torch.allclose(before[ALPHA], after_id[ALPHA])
    # BUFF 自己的行变了，点名它的 BETA 不受影响：只借编号嵌入。
    net.row_features[BUFF] += 1.0
    after_row = net.static_table().detach()
    assert not torch.allclose(after_id[BUFF], after_row[BUFF])
    assert torch.allclose(after_id[BETA], after_row[BETA])
    # 只借一层：TRINKET 点名 ALPHA，ALPHA 自己不点名谁；改 BUFF 不碰 TRINKET。
    assert torch.allclose(before[TRINKET], after_row[TRINKET])


def test_sampling_table_is_recomputed_when_weights_change():
    frame, _ = combat_frame()
    batch = batch_of(frame, full=True)
    sampler = SamplingForward(network(seed=0), entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, common_length=None, fp16=False)
    before = sampler(batch).scores
    other = network(seed=1)
    sampler.load_weights(other.state_dict())
    after = sampler(batch).scores
    expected = learner_forward(other, batch, fp16=False).scores
    assert not torch.allclose(before, after)
    assert torch.allclose(after, expected, atol=1e-5)


def test_each_sampler_keeps_its_own_weights_and_table():
    frame, _ = combat_frame()
    batch = batch_of(frame, full=True)
    shared = network(seed=0)
    first = SamplingForward(shared, entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, common_length=None, fp16=False)
    second = SamplingForward(shared, entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, common_length=None, fp16=False)
    old = second(batch)
    other = network(seed=1)
    first.load_weights(other.state_dict())
    # 经一个换了权重，另一个仍完整地用原来那一份：不会出现新权重配旧静态表示的混合。
    kept = second(batch)
    assert torch.equal(kept.scores, old.scores) and torch.equal(kept.values, old.values)
    expected = learner_forward(other, batch, fp16=False).scores
    assert torch.allclose(first(batch).scores, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# 压缩：哪些记录逐条，哪些汇进所属记录或池化槽
# ---------------------------------------------------------------------------


def plan_of(*frames: Frame):
    return inputs.FrameEncoder().plan(batch_of(*frames))


def test_powers_and_intents_join_their_creature_and_piles_pool_by_zone():
    frame, at = combat_frame()
    plan = plan_of(frame)
    slot = plan.record_slot[0]
    target = plan.record_target[0]
    # 全局槽、五个池化槽（抽牌堆、弃牌堆、消耗堆、正在打出、遗物；后两堆空着也留），再是玩家、敌人、两张手牌。
    assert plan.attention_count.tolist() == [1 + 5 + 4]
    assert [slot[at[name]].item() for name in ("player", "enemy", "hand_alpha", "hand_beta")] == [6, 7, 8, 9]
    assert target[at["intent"]] == slot[at["enemy"]] and target[at["enemy_power"]] == slot[at["enemy"]]
    assert target[at["player_power"]] == slot[at["player"]]
    assert all(slot[at[name]] == -1 and target[at[name]] == -1 for name in ("draw", "discard", "relic"))
    pool = plan.pool_type[0]
    assert (pool[at["draw"]], pool[at["discard"]], pool[at["relic"]]) == (inputs.POOL_DRAW, inputs.POOL_DISCARD, inputs.POOL_RELIC)
    assert plan.pool_weight[0, at["draw"]] == 3 and plan.pool_weight[0, at["relic"]] == 1
    position = plan.pool_position[0]
    assert [position[pool].item() for pool in inputs.COMBAT_POOLS] == [1, 2, 3, 4, 5]
    assert position[inputs.POOL_DECK] == -1 and position[inputs.POOL_MAP] == -1


def test_merged_records_are_added_to_their_owner_slot():
    frame, at = combat_frame()
    net = network()
    batch = batch_of(frame)
    plan = net.encoder.plan(batch)
    table = net.static_table()
    with torch.no_grad():
        records = net.record_embeddings(batch, table)[0]
        sequence = net.encode(batch, plan, int(plan.attention_count.max()), table)[0]
    enemy = plan.record_slot[0, at["enemy"]]
    assert torch.allclose(sequence[enemy], records[at["enemy"]] + records[at["intent"]] + records[at["enemy_power"]], atol=1e-5)
    hand = plan.record_slot[0, at["hand_alpha"]]
    assert torch.allclose(sequence[hand], records[at["hand_alpha"]], atol=1e-6)


def test_pool_slot_holds_weighted_mean_and_max_and_empty_slots_stay():
    frame, at = combat_frame()
    extra = frame.card(inputs.PILE_RECORD, BETA, zone=2, cost=1, count=1)  # 抽牌堆里第二条记录，张数不同
    net = network()
    batch = batch_of(frame)
    plan = net.encoder.plan(batch)
    table = net.static_table()
    with torch.no_grad():
        records = net.record_embeddings(batch, table)[0]
        sequence = net.encode(batch, plan, int(plan.attention_count.max()), table)[0]
        draw, other = records[at["draw"]], records[extra]
        mean = (3 * draw + other) / 4
        expected = net.pool_mix(torch.cat((mean, torch.maximum(draw, other)))) + net.pool_count(torch.tensor([math.log1p(4)]))
        expected = expected + net.pool_kind.weight[inputs.POOL_DRAW]
        empty = net.pool_mix(torch.zeros(2 * net.width)) + net.pool_count(torch.zeros(1)) + net.pool_kind.weight[inputs.POOL_EXHAUST]
    assert torch.allclose(sequence[1], expected, atol=1e-5)
    assert torch.allclose(sequence[3], empty, atol=1e-6)


def test_bundle_members_join_their_own_option_only():
    frame = Frame(occasion=7, in_combat=False)
    frame.entity(inputs.PLAYER, HERO)
    first = frame.entity(inputs.OPTION, 1, zone=7)
    second = frame.entity(inputs.OPTION, 1, zone=7)
    members = {
        first: [frame.card(inputs.OPTION_MEMBER, ALPHA, zone=7, cost=2, count=2, owner=first)],
        second: [frame.card(inputs.OPTION_MEMBER, ALPHA, zone=7, cost=2, owner=second), frame.card(inputs.OPTION_MEMBER, BETA, zone=7, cost=1, owner=second)],
    }
    frame.candidate(9, first)
    frame.candidate(9, second)
    net = network()
    batch = batch_of(frame)
    plan = net.encoder.plan(batch)
    table = net.static_table()
    with torch.no_grad():
        records = net.record_embeddings(batch, table)[0]
        sequence = net.encode(batch, plan, int(plan.attention_count.max()), table)[0]
    expected_first = records[first] + 2 * records[members[first][0]]
    expected_second = records[second] + records[members[second][0]] + records[members[second][1]]
    assert torch.allclose(sequence[plan.record_slot[0, first]], expected_first, atol=1e-5)
    assert torch.allclose(sequence[plan.record_slot[0, second]], expected_second, atol=1e-5)
    assert plan.pointer_slot[0, :2, 0].tolist() == [plan.record_slot[0, first].item(), plan.record_slot[0, second].item()]


def map_frame(*, route: bool) -> tuple[Frame, dict[str, int]]:
    """不在战斗中：地图三行，当前在第 1 行；route 为真时是选路线，否则是休息点。"""
    frame = Frame(occasion=3 if route else 8, in_combat=False)
    at = {"player": frame.entity(inputs.PLAYER, HERO)}
    at["deck"] = frame.card(inputs.PILE_RECORD, ALPHA, zone=5, cost=2, count=5)
    at["row0"] = frame.entity(inputs.MAP_POINT, MAP_MONSTER, values={0: 0, 1: 3, 2: 1, 3: 0, 4: 0b0001000})
    at["row1"] = frame.entity(inputs.MAP_POINT, MAP_MONSTER, values={0: 1, 1: 3, 2: 1, 3: 1, 4: 0b0010100})
    at["row2a"] = frame.entity(inputs.MAP_POINT, MAP_MONSTER, values={0: 2, 1: 2})
    at["row2b"] = frame.entity(inputs.MAP_POINT, MAP_MONSTER, values={0: 2, 1: 4})
    if route:
        frame.candidate(10, at["row2a"])
        frame.candidate(10, at["row2b"])
    else:
        at["option"] = frame.entity(inputs.OPTION, 1, zone=7)
        frame.candidate(9, at["option"])
        frame.candidate(11)
    return frame, at


def test_route_frame_expands_map_points_from_the_current_row_on():
    frame, at = map_frame(route=True)
    plan = plan_of(frame)
    slot, pool = plan.record_slot[0], plan.pool_type[0]
    assert slot[at["row0"]] == -1 and pool[at["row0"]] == 0  # 行号小于当前位置：不逐条、也不汇
    for name in ("row1", "row2a", "row2b"):
        assert slot[at[name]] >= 0 and pool[at[name]] == inputs.POOL_MAP  # 逐条，并照旧汇进地图的池化槽
    assert plan.attention_count.tolist() == [1 + 3 + 1 + 3]
    assert plan.pointer_slot[0, :2, 0].tolist() == [slot[at["row2a"]].item(), slot[at["row2b"]].item()]


def test_other_out_of_combat_frames_only_pool_the_map():
    frame, at = map_frame(route=False)
    plan = plan_of(frame)
    slot, pool = plan.record_slot[0], plan.pool_type[0]
    assert all(slot[at[name]] == -1 for name in ("row0", "row1", "row2a", "row2b", "deck"))
    assert pool[at["row0"]] == 0 and all(pool[at[name]] == inputs.POOL_MAP for name in ("row1", "row2a", "row2b"))
    assert plan.attention_count.tolist() == [1 + 3 + 2]


def test_map_children_bits_become_column_switches():
    frame, at = map_frame(route=True)
    numbers = inputs.FrameEncoder().entity_inputs(batch_of(frame)).numbers[0, at["row1"]].view(-1, 3)
    first = number_column(ENTITY_NUMBERS, "下一行第 0 列有子节点")
    assert numbers[first : first + 7, 0].tolist() == [0, 0, 1, 0, 1, 0, 0]


def test_picking_from_the_deck_expands_only_the_pointed_records():
    frame = Frame(occasion=4, in_combat=False)
    frame.entity(inputs.PLAYER, HERO)
    chosen = frame.card(inputs.PILE_RECORD, ALPHA, zone=5, cost=2, count=2)
    other = frame.card(inputs.PILE_RECORD, BETA, zone=5, cost=1, count=4)
    frame.candidate(5, chosen)
    frame.candidate(5, chosen)
    plan = plan_of(frame)
    assert plan.record_slot[0, chosen] >= 1 + 3 and plan.record_slot[0, other] == -1
    assert plan.pool_type[0, chosen] == plan.pool_type[0, other] == inputs.POOL_DECK
    assert plan.pool_weight[0, chosen] == 2


# ---------------------------------------------------------------------------
# 指针
# ---------------------------------------------------------------------------


def two_same_cards_frame(second_cost: int) -> tuple[Frame, int, int]:
    """战斗中从弃牌堆选一张：两张同编号的牌，公开费用不同，各被一个候选动作指到。"""
    frame = Frame(occasion=4, in_combat=True)
    frame.entity(inputs.PLAYER, HERO)
    frame.entity(inputs.ENEMY, FOE)
    frame.card(inputs.PILE_RECORD, BETA, zone=3, cost=1, count=3)
    cheap = frame.card(inputs.PILE_RECORD, ALPHA, zone=3, cost=1)
    dear = frame.card(inputs.PILE_RECORD, ALPHA, zone=3, cost=second_cost)
    frame.candidate(5, cheap)
    frame.candidate(5, dear)
    return frame, cheap, dear


def test_two_same_id_cards_with_different_costs_each_reach_their_own_slot():
    frame, cheap, dear = two_same_cards_frame(second_cost=2)
    net = network()
    batch = batch_of(frame)
    plan = net.encoder.plan(batch)
    table = net.static_table()
    with torch.no_grad():
        records = net.record_embeddings(batch, table)[0]
        sequence = net.encode(batch, plan, int(plan.attention_count.max()), table)[0]
    targets = plan.pointer_slot[0, :2, 0].tolist()
    assert targets[0] != targets[1]
    pool_slots = len(inputs.COMBAT_POOLS)
    assert all(pool_slots < target < plan.attention_count[0] for target in targets)  # 不是全局槽、池化槽或补齐的位置
    assert torch.allclose(sequence[targets[0]], records[cheap], atol=1e-6)
    assert torch.allclose(sequence[targets[1]], records[dear], atol=1e-6)
    assert not torch.allclose(records[cheap], records[dear])
    # 打分头实际取到的就是各自目标槽的主干输出。
    captured = {}
    hooks = [
        net.final_norm.register_forward_hook(lambda module, args, output: captured.__setitem__("trunk", output.detach())),
        net.pointers[0].register_forward_pre_hook(lambda module, args: captured.__setitem__("pointer", args[0].detach())),
    ]
    learner_forward(net, batch, fp16=False)
    for hook in hooks:
        hook.remove()
    trunk, pointer = captured["trunk"][0], captured["pointer"][0]
    assert torch.equal(pointer[0], trunk[targets[0]]) and torch.equal(pointer[1], trunk[targets[1]])
    assert not torch.equal(trunk[targets[0]], trunk[targets[1]])

    # 只改第二张的费用：第一张的槽和它的分数不动，第二张的跟着变。
    changed, _, _ = two_same_cards_frame(second_cost=3)
    both = batch_of(frame, changed)
    scores = learner_forward(net, both, fp16=False).scores
    with torch.no_grad():
        inputs_both = net.encode(both, net.encoder.plan(both), int(plan.attention_count.max()), table)
    assert torch.allclose(inputs_both[0, targets[0]], inputs_both[1, targets[0]])
    assert not torch.allclose(inputs_both[0, targets[1]], inputs_both[1, targets[1]])
    assert scores[0, 1] != scores[1, 1]


def test_two_pile_records_that_differ_only_in_the_damage_change_get_different_inputs():
    # 弃牌堆里同一张卡、同样费用的两条记录，只差在牌面伤害相对内容表的变化（数值第 12 个，例如打出过一次的 Rampage）。
    frame, plain, grown = two_same_cards_frame(second_cost=1)
    frame.entities[grown][5 + 12] = 5
    net = network()
    batch = batch_of(frame)
    numbers = net.encoder.entity_inputs(batch).numbers[0]
    column = number_column(ENTITY_NUMBERS, "牌面伤害的变化")
    assert numbers[plain].view(-1, 3)[column].tolist() == [0.0, 0.0, 0.0]
    assert numbers[grown].view(-1, 3)[column].tolist() == pytest.approx([5 / 256, math.log1p(5), 0.0])
    with torch.no_grad():
        records = net.record_embeddings(batch, net.static_table())[0]
    assert not torch.allclose(records[plain], records[grown])


def test_pointer_to_a_creature_takes_the_creature_slot():
    frame, at = combat_frame()
    plan = plan_of(frame)
    assert plan.pointer_slot[0, 1].tolist() == [plan.record_slot[0, at["hand_alpha"]].item(), plan.record_slot[0, at["enemy"]].item()]
    assert plan.pointer_slot[0, 0].tolist() == [-1, -1]


# ---------------------------------------------------------------------------
# 打分头、价值头、长度
# ---------------------------------------------------------------------------


def test_run_preference_offset_moves_only_out_of_combat_rows():
    combat, _ = combat_frame()
    outside, _ = map_frame(route=True)
    net = network()
    batch = batch_of(combat, outside)
    plain = learner_forward(net, batch, fp16=False).scores
    shifted = learner_forward(net, batch, torch.ones(2, net.width), fp16=False).scores
    assert torch.equal(plain[0], shifted[0])
    assert not torch.allclose(plain[1, :2], shifted[1, :2])
    with torch.no_grad():
        net.score_weights[IN_COMBAT] += 1.0
    moved = learner_forward(net, batch, fp16=False).scores
    assert torch.equal(moved[1], plain[1]) and not torch.allclose(moved[0, :3], plain[0, :3])
    with torch.no_grad():
        net.score_weights[OUT_OF_COMBAT] += 1.0
    moved_out = learner_forward(net, batch, fp16=False).scores
    assert torch.equal(moved_out[0], moved[0]) and not torch.allclose(moved_out[1, :2], moved[1, :2])


def test_scores_cover_valid_candidates_and_value_head_has_eight_outputs():
    frame, _ = combat_frame()
    scores, values, _ = learner_forward(network(), batch_of(frame, full=True), fp16=False)
    assert scores.shape == (1, CANDIDATE_LIMIT) and values.shape == (1, 8)
    assert torch.isfinite(scores[0, :3]).all() and torch.isinf(scores[0, 3:]).all()


def test_learner_padding_lengths_change_without_changing_weights():
    frames = [combat_frame()[0], map_frame(route=True)[0], two_same_cards_frame(2)[0]]
    net = network()
    tight, tight_values, _ = learner_forward(net, batch_of(*frames), fp16=False)
    wide, wide_values, _ = learner_forward(net, batch_of(*frames, full=True), fp16=False)
    assert tight.shape[1] < wide.shape[1]
    assert torch.allclose(tight, wide[:, : tight.shape[1]], atol=1e-5)
    assert torch.allclose(tight_values, wide_values, atol=1e-5)
    # 过注意力的条数补得更长也一样。
    batch = batch_of(*frames)
    plan = net.encoder.plan(batch)
    longer, _ = net(batch, plan, int(plan.attention_count.max()) + 7, net.static_table(), torch.zeros(3, net.width))
    assert torch.allclose(tight, longer, atol=1e-5)


def long_frame(potions: int) -> Frame:
    frame = Frame(occasion=2, in_combat=False)
    frame.entity(inputs.PLAYER, HERO)
    for index in range(potions):
        frame.entity(inputs.POTION, TRINKET, values={0: index})
    frame.candidate(9, 1)
    frame.candidate(11)
    return frame


def test_sampler_uses_common_length_unless_some_frame_needs_more():
    common = 10
    net = network()
    sampler = SamplingForward(net, entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, common_length=common, fp16=False)
    assert sampler.fallback_length == ENTITY_LIMIT + 5 + 1
    short = [long_frame(2), combat_frame()[0]]  # 过注意力 1+3+3 和 1+5+4 条
    scores, values, length, _, _ = sampler(batch_of(*short, full=True))
    assert length == common
    # 一帧超过常用档，这次前向全部走保底档；其余各帧的输出不受影响，网络一侧不截断。
    mixed, mixed_values, mixed_length, _, _ = sampler(batch_of(*short, long_frame(ENTITY_LIMIT - 1), full=True))
    assert mixed_length == sampler.fallback_length
    assert torch.allclose(mixed[:2], scores, atol=1e-5) and torch.allclose(mixed_values[:2], values, atol=1e-5)
    assert torch.isfinite(mixed[2, :2]).all()
    evaluation = SamplingForward(net, entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, common_length=None, fp16=False)
    assert evaluation(batch_of(*short, full=True)).attention_length == evaluation.fallback_length
    with pytest.raises(ValueError, match="上限"):
        sampler(batch_of(*short))


def test_sampler_reports_the_longest_attention_count_it_actually_ran():
    net = network()
    sampler = SamplingForward(net, entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, common_length=24, fp16=False)
    # 两次都走常用档 24，补到的长度相同；实际最多的条数各是那次最长的一帧：1 个全局槽 + 3 个池化槽 + 玩家和各瓶药水。
    for potions in (4, 12):
        batch = batch_of(long_frame(2), long_frame(potions), full=True)
        outputs = sampler(batch)
        assert (outputs.attention_length, outputs.attention_count_max) == (24, 1 + 3 + 1 + potions)
        assert outputs.attention_count_max == int(net.encoder.plan(batch).attention_count.max())


def dangling_long_frame(pointer: int) -> Frame:
    """过注意力 13 条（超过常用档 10）的帧：第一个候选动作的指针是 pointer，第二个候选动作指向第一个补齐位，悬空。"""
    frame = Frame(occasion=2, in_combat=False)
    frame.entity(inputs.PLAYER, HERO)
    for index in range(8):
        frame.entity(inputs.POTION, TRINKET, values={0: index})
    frame.candidate(9, pointer)
    frame.candidate(9, 9)
    return frame


def test_a_long_frame_with_a_dangling_pointer_leaves_the_other_frames_of_its_forward_alone():
    net = network()
    sampler = SamplingForward(net, entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, common_length=10, fp16=False)
    good = long_frame(2)  # 过注意力 7 条
    bad = dangling_long_frame(8)  # 有效指针：第 9 条记录，槽在常用档之外
    alone = sampler(batch_of(good, full=True))

    scores, values, length, dangling, longest = sampler(batch_of(good, bad, full=True))

    # 悬空的帧不让这次前向走保底档，也不计入实际最多的条数；它落在补齐长度之外的指针槽按没有指针算，不越界。
    assert (length, dangling, longest) == (10, [False, True], 7)
    assert torch.allclose(scores[0], alone.scores[0], atol=1e-5) and torch.allclose(values[0], alone.values[0], atol=1e-5)


def test_a_pointer_slot_beyond_the_padded_length_counts_as_no_pointer():
    net = network()

    def score_inputs(pointer: int) -> torch.Tensor:
        batch = batch_of(long_frame(2), dangling_long_frame(pointer), full=True)
        with torch.no_grad():
            outputs = net.outputs(batch, net.encoder.plan(batch), 10, net.static_table(), torch.zeros(2, net.width))
        return outputs.score_inputs[1]

    # 同一坏帧、同样的槽布局（另一处悬空指针也留着），只把越界的那个指针换成没有指针：打分头的输入相同。
    assert torch.allclose(score_inputs(8), score_inputs(-1), atol=1e-6)


# ---------------------------------------------------------------------------
# 权重文件
# ---------------------------------------------------------------------------


def test_weights_file_round_trip_and_refuses_other_tables(tmp_path):
    net = network("192x4")
    path = tmp_path / "weights.pt"
    save_weights(net, path)
    loaded = load_weights(path, STATIC).eval()
    frame, _ = combat_frame()
    batch = batch_of(frame)
    assert loaded.size == "192x4"
    assert torch.equal(learner_forward(net, batch, fp16=False)[0], learner_forward(loaded, batch, fp16=False)[0])

    other_vocabulary = build_static_inputs(*tables(names=[*VOCABULARY_NAMES[:-1], "monster_move:FOE.SLAM"]))
    with pytest.raises(WeightsMismatch, match="vocabulary_sha256"):
        load_weights(path, other_vocabulary)
    other_columns = build_static_inputs(*tables({**CONTENT_ROWS, BETA: {**CONTENT_ROWS[BETA], "commands": ["Cmd.Hit", "Cmd.Solo"]}}))
    with pytest.raises(WeightsMismatch, match="content_columns_sha256"):
        load_weights(path, other_columns)


# 只算主干各层的参数个数：ADR 0004 写参照项目的 6 层、宽 256 约 480 万，同样宽的 4 层按比例约 320 万。
@pytest.mark.parametrize("size, backbone", [("256x4", 3.2e6), ("256x6", 4.8e6)])
def test_the_256_wide_sizes_run_forward_and_round_trip_their_weights(tmp_path, size, backbone):
    net = network(size)
    assert sum(parameter.numel() for parameter in net.blocks.parameters()) == pytest.approx(backbone, rel=0.02)
    assert [block.heads for block in net.blocks] == [4] * int(size[-1])
    frame, _ = combat_frame()
    batch = batch_of(frame)
    scores, values = learner_forward(net, batch, fp16=False)[:2]
    assert int(torch.isfinite(scores).sum()) == 3 and torch.isfinite(values).all()

    path = tmp_path / "weights.pt"
    save_weights(net, path)
    loaded = load_weights(path, STATIC).eval()
    assert loaded.size == size
    assert torch.equal(scores, learner_forward(loaded, batch, fp16=False)[0])


# ---------------------------------------------------------------------------
# 显卡
# ---------------------------------------------------------------------------

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="要有显卡")


@needs_gpu
def test_compiled_and_uncompiled_paths_share_weights_on_gpu():
    net = network("192x4").cuda()
    frames = [combat_frame()[0], map_frame(route=True)[0], two_same_cards_frame(2)[0]]
    common = 10
    plain = SamplingForward(net, entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, common_length=common)
    compiled = SamplingForward(net, entity_limit=ENTITY_LIMIT, candidate_limit=CANDIDATE_LIMIT, common_length=common, compiled=True)
    # 行数相同的两批：一批都放得进常用档，一批有一帧要走保底档。
    batches = (batch_of(*frames, long_frame(2), full=True), batch_of(*frames, long_frame(ENTITY_LIMIT - 1), full=True))
    for batch, wanted in zip(batches, (common, plain.fallback_length)):
        batch = batch.to("cuda")
        expected, expected_values, length, _, _ = plain(batch)
        scores, values, compiled_length, _, _ = compiled(batch)
        assert length == compiled_length == wanted
        valid = torch.isfinite(expected)
        assert torch.equal(valid, torch.isfinite(scores))
        assert torch.allclose(scores[valid], expected[valid], atol=2e-2)
        assert torch.allclose(values, expected_values, atol=2e-2)
    other = network("192x4", seed=1).state_dict()
    plain.load_weights(other)
    compiled.load_weights(other)
    batch = batches[0].to("cuda")
    expected = plain(batch).scores
    scores = compiled(batch).scores
    valid = torch.isfinite(expected)
    assert torch.allclose(scores[valid], expected[valid], atol=2e-2)


@pytest.mark.skipif(
    "NEOWMIND_GAME_DIR" not in os.environ or not HOST_BINARY.exists() or not torch.cuda.is_available(),
    reason="要有构建好的宿主、NEOWMIND_GAME_DIR 指向的固定版本副本和显卡",
)
def test_real_host_frames_point_at_their_own_slots_on_gpu():
    import random
    import subprocess

    payloads: list[bytes] = []
    with tempfile.TemporaryDirectory(prefix="neowmind-") as directory:
        socket_path = Path(directory) / "host.sock"
        with HostListener(socket_path) as listener:
            process = subprocess.Popen([str(HOST_BINARY), "serve", "--record-dir", directory, "--socket", str(socket_path)])
            try:
                connection = listener.accept(120.0)
                hello = connection.hello
                character = character_id(connection, "CHARACTER.IRONCLAD")
                for run_id, (seed, ascension) in enumerate(zip(generate_seeds(2, batch_seed=46), (0, 10))):
                    rng = random.Random(f"46:{seed}:{ascension}")
                    connection.start_run(seed, ascension, character, 3000, run_id)
                    while isinstance(message := connection.receive(), Step):
                        payloads.append(message.payload)
                        connection.act(message.step, rng.randrange(message.globals[22]))
                connection.close()
                assert process.wait(timeout=60) == 0
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()

    static = build_static_inputs(hello.vocabulary, hello.content_table)
    net = PolicyNetwork("192x4", static).cuda().eval()
    sampler = SamplingForward(net, entity_limit=hello.entity_limit, candidate_limit=hello.candidate_limit)
    rows = 32
    for start in range(0, len(payloads), rows):
        chunk = payloads[start : start + rows]
        batch = raw_batch(chunk, hello.entity_limit, hello.candidate_limit, entity_length=hello.entity_limit, candidate_length=hello.candidate_limit, rows=rows).to("cuda")
        plan = net.encoder.plan(batch)
        count = len(chunk)
        pointers = batch.candidates[:count, :, 1:3].long()
        valid = plan.candidate_valid[:count, :, None] & (pointers >= 0)
        record_slot = torch.gather(plan.record_slot[:count], 1, pointers.clamp(min=0).flatten(1)).view_as(pointers)
        # 每个指针都落在所指记录自己的、未掩码的槽上，不是全局槽或池化槽。
        assert torch.equal(plan.pointer_slot[:count][valid], record_slot[valid])
        pool_slots = torch.where(plan.in_combat[:count], 5, 3)[:, None, None].expand_as(pointers)
        assert (record_slot[valid] > pool_slots[valid]).all()
        assert (record_slot[valid] < plan.attention_count[:count, None, None].expand_as(pointers)[valid]).all()
        scores, values, _, dangling, _ = sampler(batch)
        assert not any(dangling)
        assert torch.isfinite(scores[:count][plan.candidate_valid[:count]]).all() and torch.isfinite(values[:count]).all()
    assert len(payloads) > 50
