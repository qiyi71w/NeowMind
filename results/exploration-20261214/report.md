# 成绩报告

本报告只作描述：读数是本项目各遍在固定种子池上的观测值，参照值是对方作者自报的数字。报告不对总体胜率下结论；名义区间只作描述，不用来放行，也不用来挑报哪一点。成绩旁的说明见末尾。

## 成绩表

每遍一行，作废的遍也列。探索阶段的一遍取终点的探索池，最终那一遍取放行读数评完了的最后一段终点的封存池。五个量依次是通关（胜率）、进第二幕、进第三幕、打到最终 Boss 的占比和平均到达层数；按网络决策算的位置是模拟步除以这一遍实测的模拟步与网络决策数之比；累计训练时间不含评测。

| 组 | 第几遍 | 流名 | 作废 | 池 | 模拟步 | 按网络决策算的位置 | 累计训练时间（小时） | 进阶 10 通关 | 进阶 10 进第二幕 | 进阶 10 进第三幕 | 进阶 10 打到最终 Boss | 进阶 10 平均到达层数 | 进阶 0 通关 | 进阶 0 进第二幕 | 进阶 0 进第三幕 | 进阶 0 打到最终 Boss | 进阶 0 平均到达层数 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 对照组 | 第 1 遍 | exploration-control-1 | 否 | 探索池 | 4.3 亿 | 约 3.54 亿 | 15.6 | 0.05% | 64.6% | 16.4% | 0.95% | 25.91 | 13.05% | 93.95% | 67.0% | 51.1% | 40.69 |
| 候选做法组 | 第 1 遍 | exploration-alternative-1 | 否 | 探索池 | 4.3 亿 | 约 3.49 亿 | 15.6 | 0.0% | 62.1% | 12.5% | 0.45% | 24.7 | 7.35% | 92.55% | 64.5% | 41.75% | 39.62 |
| 对照组 | 第 2 遍 | exploration-control-2 | 否 | 探索池 | 4.3 亿 | 约 3.63 亿 | 16.2 | 0.0% | 63.65% | 14.6% | 0.6% | 25.04 | 9.7% | 92.75% | 67.45% | 44.15% | 39.79 |
| 候选做法组 | 第 2 遍 | exploration-alternative-2 | 否 | 探索池 | 4.3 亿 | 约 3.57 亿 | 15.6 | 0.0% | 63.25% | 12.4% | 0.6% | 25.13 | 10.3% | 92.7% | 60.4% | 44.45% | 39.43 |
| 对照组 | 第 3 遍 | exploration-control-3 | 否 | 探索池 | 4.3 亿 | 约 3.56 亿 | 15.9 | 0.1% | 58.85% | 13.75% | 0.95% | 24.27 | 14.55% | 93.4% | 66.25% | 46.9% | 40.15 |
| 候选做法组 | 第 3 遍 | exploration-alternative-3 | 否 | 探索池 | 4.3 亿 | 约 3.5 亿 | 15.6 | 0.0% | 63.35% | 13.85% | 0.45% | 25.15 | 8.15% | 93.25% | 55.5% | 38.9% | 38.42 |

## 探索阶段的判定

- 结论：首选未过；备选进阶 10 平均到达层数上没量出差别
- 注：6 遍合并的进阶 10 胜率是 0.025%，低于 5%，主指标换成探索池上进阶 10 的平均到达层数；这个结论只说到达层数，不说、也不暗示胜率提高
- 主指标：探索池上进阶 10 的平均到达层数（6 遍合并的进阶 10 胜率 0.025%）
- 对照组 3 遍：25.91、25.04、24.27；候选做法组 3 遍：24.7、25.13、25.15
- 判定只看有效的 3 遍对 3 遍：候选做法 3 遍全都严格高过对照组 3 遍是有效，全都严格低于是更差，交叠或相接是没量出差别；组内同分不妨碍判定。
- 两组平均的差（候选做法组减对照组）−0.08 层，区间 [−1.45, +1.30]：只作说明，不参与判定
- 带不带进最终那一遍：不带
- 探索池被 6 遍训练读过
- 对照组的 8% 线：对照组已跑完的 3 遍，终点开发池前 500 个种子上进阶 10 胜率的平均是 0.0%，低于 8%：停下查程序缺陷，取法不改；探索阶段跑完之后仍低于 8%，作者选了"就此报告"

## 成绩旁的说明

1. **参照数字的来历**：参照数字是对方作者自报的，来自别的游戏版本、别的种子集、别的引擎，和本项目的成绩不是同种子配对；名义区间按两个互不相关的样本算。读数：spire-mentor 在 5 亿决策处 27.8%（1,000 局）；AlphaDefect 在 7.4 亿决策处 57.3%（1,000 局）；spire-mentor 在 10 亿决策处 49.45%（2,000 局）；spire-mentor 在 20 亿决策处 57.0%（2,000 局）；spire-mentor 在 30 亿决策处 61.6%（2,000 局）。来源：评测协议"成绩报告"一节的参照值表。
2. **横轴口径**：放行时拿本项目的模拟步直接对 spire-mentor 的决策数，不换算。本项目的模拟步含只有一个候选动作、由宿主自己走的步，比网络决策多，所以按模拟步比只会对本项目不利。每个点另给出按网络决策数算的位置（模拟步 ÷ 实测的比）。读数：实测的模拟步 ÷ 网络决策数：对照组第 1 遍（到 4.3 亿）1.213；候选做法组第 1 遍（到 4.3 亿）1.231；对照组第 2 遍（到 4.3 亿）1.186；候选做法组第 2 遍（到 4.3 亿）1.206；对照组第 3 遍（到 4.3 亿）1.208；候选做法组第 3 遍（到 4.3 亿）1.228。来源：各遍训练段的记录 segment.json 的 segment_steps、network_decisions（记下了这两个数的训练段；被杀、没留下收场记录的不算）。
3. **spire-mentor 曲线的来历**：spire-mentor 的前 5 亿决策有旧网络带着，它的读数在它自己的开发种子上读、带选择偏差，30 亿之前的点跨了它自己模拟器的更新。读数：作者自述：前 0.8 亿决策由两个旧网络示范，0.8–5 亿带一项逐渐衰减的模仿拉力；1 亿到 7.5 亿的点在 1,000 个开发种子上读，10 亿起在 2,000 个上读。来源：spire-mentor 作者的自述。
4. **评的是哪份权重**：评的是滑动平均权重；按网络给的概率抽动作，每局的随机数由种子和进阶定，不带搜索；整局偏好恒为零。读数：checkpoint-000101-evaluation.pt、checkpoint-000102-evaluation.pt、checkpoint-000104-evaluation.pt、checkpoint-000105-evaluation.pt。来源：评测组结果的 checkpoint；评测协议"打法"一节。
5. **模型拿到的信息**：模型拿到的信息比同类项目少。读数：不给敌人当前招式的内部编号、下下招的概率、试走一步的后果。来源：ADR 0002（信息边界）。
6. **Crystal Sphere**：Crystal Sphere 小游戏由写死的规则代打，不由模型决策。读数：报告用到的评测局里遇到 Crystal Sphere 2,478 次。来源：评测组结果里每局的 crystal_sphere_encounters。
7. **评测局里的溢出、崩溃和触顶**：评测局里实体记录或候选动作超出帧的上限时照规则截断，宿主崩溃和触到单局步数上限的局计为输。读数：报告用到的评测局共 30,000 局：宿主崩溃 0 局，触到单局步数上限 2 局，都计为输；其余 30,000 局里实体记录或候选动作溢出的帧 0 帧（在 0 局里）。来源：评测组结果里每局的 overflow_frames 和 end_reason。
8. **实机对拍的覆盖面**：宿主和实机的等价只由实机对拍证明到比到的部分；没比到的部分未验证。读数：宿主 commit 9f550b1d4d3527092d8a3ae7cacf470200ba387b（对照组第 1 遍、候选做法组第 1 遍、对照组第 2 遍、候选做法组第 2 遍、对照组第 3 遍、候选做法组第 3 遍）：比了 5 份记录（正式记录 4 份），全部逐点通过；硬下限达到。比到的房间：MapRoom 2、ancient 7、boss 2、elite 4、event 13、monster 18、rest_site 7、shop 4、treasure 3；比到的决策：MapRoom 的 决策 VoteForMapCoordAction 2、ancient 的 event_option 7、ancient 的 rewards_offered 1、ancient 的 决策 VoteForMapCoordAction 6、ancient 的 比对点 save_run 14、ancient 的 选牌 FromChooseACardScreen 1、ancient 的 领奖励 RelicReward 2、boss 的 act_ready 2、boss 的 action_resumed 5、boss 的 rewards_offered 2、boss 的 决策 EndPlayerTurnAction 14、boss 的 决策 PlayCardAction 55、boss 的 决策 UsePotionAction 2、boss 的 决策 VoteToMoveToNextActAction 2、boss 的 比对点 action_boundary 28、boss 的 比对点 checksum 131、boss 的 比对点 save_run 4、boss 的 选牌 FromChooseACardScreen 1、boss 的 选牌 FromHandForUpgrade 4、boss 的 领奖励 CardReward 2、boss 的 领奖励 GoldReward 2、elite 的 action_resumed 3、elite 的 rewards_offered 4、elite 的 决策 EndPlayerTurnAction 18、elite 的 决策 PlayCardAction 66、elite 的 决策 UsePotionAction 2、elite 的 决策 VoteForMapCoordAction 4、elite 的 比对点 action_boundary 35、elite 的 比对点 checksum 159、elite 的 比对点 save_run 8、elite 的 选牌 FromHandForUpgrade 3、elite 的 领奖励 CardReward 4、elite 的 领奖励 GoldReward 4、elite 的 领奖励 PotionReward 1、elite 的 领奖励 RelicReward 4、event 的 event_option 14、event 的 rewards_offered 1、event 的 决策 VoteForMapCoordAction 13、event 的 比对点 checksum 4、event 的 比对点 save_run 13、event 的 选牌 FromDeckForEnchantment 1、event 的 选牌 FromDeckForRemoval 1、event 的 选牌 FromDeckGeneric 1、event 的 选牌 FromSimpleGridForRewards 2、event 的 领奖励 PotionReward 1、monster 的 action_resumed 7、monster 的 rewards_offered 16、monster 的 决策 EndPlayerTurnAction 50、monster 的 决策 PlayCardAction 160、monster 的 决策 UsePotionAction 5、monster 的 决策 VoteForMapCoordAction 15、monster 的 比对点 action_boundary 100、monster 的 比对点 checksum 444、monster 的 比对点 save_run 35、monster 的 选牌 FromChooseACardScreen 1、monster 的 选牌 FromCombatPile 2、monster 的 选牌 FromHandForUpgrade 4、monster 的 领奖励 CardReward 16、monster 的 领奖励 GoldReward 16、monster 的 领奖励 PotionReward 11、rest_site 的 rewards_offered 3、rest_site 的 休息点 HealRestSiteOption 3、rest_site 的 休息点 LiftRestSiteOption 2、rest_site 的 休息点 SmithRestSiteOption 2、rest_site 的 决策 VoteForMapCoordAction 6、rest_site 的 比对点 checksum 1、rest_site 的 比对点 save_run 7、rest_site 的 选牌 FromDeckForUpgrade 2、shop 的 决策 VoteForMapCoordAction 4、shop 的 商店 MerchantCardEntry 1、shop 的 商店 MerchantPotionEntry 3、shop 的 比对点 checksum 2、shop 的 比对点 save_run 4、treasure 的 rewards_offered 3、treasure 的 决策 PickRelicAction 3、treasure 的 决策 VoteForMapCoordAction 3、treasure 的 宝箱 选遗物 3、treasure 的 比对点 checksum 3、treasure 的 比对点 save_run 3；比到的情形：打出会消耗的牌 10、同一回合消耗之后再出牌或结束回合 27、多回合的战斗 24、前一个动作还在播动画时连着出牌 178、动作队列里还有没执行完的动作时按结束回合 53、同一场战斗换着打不同的敌人 8、对自己用的药水 9、抽牌堆抽空 25、弃牌堆洗回去 21、从手牌选牌 11、从牌组选：升级 2、从牌组选：删牌 1、战斗奖励里选牌 21、跳过选牌奖励 1、Neow 的不同选项（选过几种） 5、事件里有多步选项的 1、休息点休息 3、休息点升级 2、宝箱选遗物 3、商店买牌 1、商店买药水 3、进下一幕 2、领金币奖励 22、领遗物奖励 6、领药水奖励 11。未验证：没比到的房间 无；没比到的场合 reward_skip、merchant_card_removal、minigame_started、minigame_tool、minigame_click、minigame_rewards；没走到的情形 药水指向敌人、丢掉药水、从牌组选：变化、宝箱跳过、商店买遗物、商店删牌、跳过一组奖励、打到一局结束；比对程序判断不了、按未验证算的情形 怪物的下一招靠随机决定、选牌时取消。来源：对拍的通过记录（neowmind.lockstep_all 写的），按各遍训练段记下的宿主构建的 commit 对上。
9. **作废的遍**：一遍只因程序缺陷或数据损坏作废，不因成绩作废；作废的遍数据保留，读数照列。读数：作废 0 遍。来源：各遍的说明 run.json 的 void。
10. **可复现的范围**：逐局可复现只在同一种环境（同一把环境钥匙）里成立，换机器、换驱动或软件版本不保证。读数：放行这些评测的通过记录：3e0653354d152c4ec272101b278c53e25c5a29bcd495544a1e245399b4bee6f1.json。来源：评测组结果的 qualification（放行它的通过记录的名字）。
11. **训练局的进阶**：训练局按事先定的比例打进阶 0：每个训练种子以 1/20 的机会打进阶 0，其余打进阶 10；成绩在进阶 10 上报告。读数：进阶 0 的局占的模拟步：对照组第 1 遍 8.499%；候选做法组第 1 遍 8.28%；对照组第 2 遍 8.463%；候选做法组第 2 遍 8.135%；对照组第 3 遍 8.453%；候选做法组第 3 遍 8.038%。来源：各遍训练段的记录 segment.json 的 low_ascension_step_share（按 segment_steps 加权；被杀、没留下收场记录的训练段不算）。
12. **最终那一遍的起点**：最终那一遍不从零练（作废之后从零重来的那一遍除外）：从探索阶段带进最终那一遍的那一组里，按事先写好的规则挑主指标最高的一遍，从它终点的评测检查点接着练，累计模拟步接着数。挑出的那一遍的成绩里有初始化和训练随机数正好走运的成分，接着练会带进后面的读数，所以和参照值的差可能偏向本项目一边，第一段最明显。这样做是为了得到尽量强的模型，是判断，没有对照。读数：这批成绩里没有最终那一遍。来源：最终那一遍的说明 run.json 的 forked_from；探索阶段各遍终点探索池的评测组结果；ADR 0021。
