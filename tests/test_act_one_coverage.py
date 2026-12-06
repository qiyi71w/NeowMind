from neowmind.act_one_coverage import count_trace, missing, rest_options

TRACE = """\
step 0 Event EventOption choice option NEOW.pages.INITIAL.options.NEW_LEAF
step 1 Event CardSelection choice pick CARD.DEFEND_IRONCLAD+0 Deck#4
step 2 Event Map choice travel 3,1
room Event Unknown depth 1 act 0 floor 2
step 3 Event EventOption choice option DENSE_VEGETATION.pages.INITIAL.options.REST
step 4 Event EventOption auto option DENSE_VEGETATION.pages.REST.options.FIGHT
room Monster Unknown depth 2 act 0 floor 2
step 5 Monster Combat choice end_turn
potion_reward_blocked
step 6 Monster Rewards choice discard_potion POTION.BLOOD_POTION[0]
step 7 Monster Rewards choice take_reward model:POTION.FIRE_POTION
step 8 Monster Rewards auto proceed
room Shop Shop depth 1 act 0 floor 3
step 9 Shop Shop choice remove_card 75
step 10 Shop CardSelection choice pick CARD.STRIKE_IRONCLAD+0 Deck#8
step 11 Shop CardSelection choice confirm
step 12 Shop Shop choice leave_shop
step 13 Shop Map auto travel 3,4
room RestSite RestSite depth 1 act 0 floor 4
step 14 RestSite RestSite choice rest_option SMITH
end Death act 0 floor 4
"""

VOCABULARY = """\
enum:RestSiteOption.HealRestSiteOption
enum:RestSiteOption.MendRestSiteOption
enum:RestSiteOption.SmithRestSiteOption
enum:RewardType.Gold
model:CARD.STRIKE_IRONCLAD
"""


def test_counts_rooms_and_occasions_from_one_trace():
    counts = count_trace(TRACE.splitlines())

    # 地图上走进去的房间才算；事件里打的战斗（栈深度 2）不算一个房间。
    assert (counts["room:Event"], counts["room:Shop"], counts["room:RestSite"], counts["room:Monster"]) == (1, 1, 1, 0)
    # Neow 不算事件房间；DENSE_VEGETATION 的第二个选项是嵌套选择。
    assert counts["event_nested"] == 1
    # 腾出一格之后拿到的药水奖励是一次替换；奖励在战斗房间里给，算战斗奖励。
    assert (counts["potion_replace"], counts["discard_potion"], counts["combat_reward"]) == (1, 1, 3)
    assert (counts["shop_remove"], counts["shop_buy"], counts["card_pick"]) == (1, 0, 2)
    # 自己走的地图步不算选路线。
    assert counts["route_choice"] == 1
    assert counts["rest:SMITH"] == 1
    assert counts["boss_won"] == 0


def test_potion_steps_and_a_cancelled_removal_count_as_nothing_else():
    trace = """\
step 0 Event Map choice discard_potion POTION.FIRE_POTION[0]
step 1 Event Map choice travel 3,1
room Event Unknown depth 1 act 0 floor 2
step 2 Event EventOption choice use_potion POTION.BLOOD_POTION[1]
step 3 Event EventOption choice option WOOD_CARVINGS.pages.INITIAL.options.BIRD
room Shop Shop depth 1 act 0 floor 3
step 4 Shop Shop choice remove_card 75
step 5 Shop CardSelection choice pick CARD.STRIKE_IRONCLAD+0 Deck#8
step 6 Shop CardSelection choice cancel
step 7 Shop Shop choice leave_shop
end StepLimit act 0 floor 3
"""

    counts = count_trace(trace.splitlines())

    # 地图上丢药水不是选路；单页事件里先用药水再点选项，没有接着出的选择；选了牌又取消，牌没删。
    assert (counts["route_choice"], counts["event_nested"], counts["shop_remove"]) == (1, 0, 0)
    assert (counts["discard_potion"], counts["use_potion"], counts["card_pick"]) == (1, 1, 1)


def test_rooms_steps_and_bosses_after_the_first_act_count_nothing():
    trace = """\
room Monster Monster depth 1 act 0 floor 2
step 0 Monster Combat choice end_turn
room Boss Boss depth 1 act 0 floor 17
boss_won act 0 ENCOUNTER.CEREMONIAL_BEAST_BOSS
room Shop Shop depth 1 act 1 floor 20
step 30 Shop Shop choice buy_card model:CARD.BASH
room RestSite RestSite depth 1 act 1 floor 21
step 31 RestSite RestSite choice rest_option HEAL
room Boss Boss depth 1 act 1 floor 34
boss_won act 1 ENCOUNTER.KAISER_CRAB_BOSS
end Death act 2 floor 40
"""

    counts = count_trace(trace.splitlines())

    assert (counts["room:Monster"], counts["room:Boss"], counts["boss_won"], counts["occasion:Combat"]) == (1, 1, 1, 1)
    assert (counts["room:Shop"], counts["shop_buy"], counts["room:RestSite"], counts["rest:HEAL"]) == (0, 0, 0, 0)


def test_rest_options_come_from_the_vocabulary_without_the_multiplayer_one():
    # 类名去掉后缀、转成大写就是走向文件里的选项编号；联机才有的 MEND 不算。
    assert rest_options(VOCABULARY.splitlines()) == ["HEAL", "SMITH"]


def test_missing_lists_every_item_never_reached():
    counts = count_trace(TRACE.splitlines())

    gaps = missing(counts, rest_options(VOCABULARY.splitlines()))

    assert "room:Boss" in gaps and "boss_won" in gaps and "rest:HEAL" in gaps
    assert "room:Shop" not in gaps and "potion_replace" not in gaps and "rest:SMITH" not in gaps
