"""对拍重走商店里的几种点法，对着真的宿主：宿主的核对场景（check-scenario --scenario lockstep-shop）同一个布置打两遍，
第一遍替记录 mod 存一份对拍记录，第二遍经对拍重走照它走；两边的事件交给比对程序比。

- 带着 LordsParasol 进店：遗物替玩家买空货架（ignore_cost），之后玩家选一张牌删。自动买下的每一件不是输入，两边各一次逐笔比；
  游戏自己的货架和两遍删牌后的牌组另行核对两边的流。
- 金币比最贵的一件少 1 时点它：游戏判为金币不够，金币和货架不变；宿主照样点一下，不算一步，之后照记录接着走。
- 药水栏满时点一瓶药水：不是金币不够，宿主没有这件的候选动作，照旧判不一致。
- 不布置、从开局走两步的那份记录交给 lockstep 命令本身重走，它写的抓取由比对程序比。
"""

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HOST_BINARY = REPO_ROOT / "host" / "NeowMind.Host" / "bin" / "Release" / "net9.0" / "linux-x64" / "neowmind-host"

pytestmark = pytest.mark.skipif(
    "NEOWMIND_GAME_DIR" not in os.environ or not HOST_BINARY.exists(),
    reason="要有构建好的宿主和 NEOWMIND_GAME_DIR 指向的固定版本副本",
)


@pytest.fixture(scope="module")
def shop(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    out = tmp_path_factory.mktemp("lockstep-shop")
    finished = subprocess.run(
        [str(HOST_BINARY), "check-scenario", "--scenario", "lockstep-shop", "--lockstep-out", str(out)],
        capture_output=True, text=True, check=False, timeout=600,
    )  # fmt: skip
    assert finished.returncode == 0, finished.stderr
    return out, json.loads(finished.stdout.strip().splitlines()[-1])


def compare(variant: Path, capture: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "neowmind.lockstep", "--record", str(variant / "record"), "--host-capture", str(capture or variant / "host.jsonl")],
        capture_output=True, text=True, check=False, cwd=REPO_ROOT,
    )  # fmt: skip


def record_events(variant: Path) -> list[dict]:
    with gzip.open(variant / "record" / "events.jsonl.gz", "rt", encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def host_events(variant: Path) -> list[dict]:
    return [json.loads(line) for line in (variant / "host.jsonl").read_text(encoding="utf-8").splitlines()]


def test_relic_bought_wares_are_compared_one_by_one_and_are_not_player_inputs(shop: tuple[Path, dict]) -> None:
    out, facts = shop
    variant, fact = out / "lords-parasol", facts["lords_parasol"]
    record, host = record_events(variant), host_events(variant)
    bought = [e for e in record if e["kind"] == "merchant_purchase"]
    assert len(bought) > 1 and all(e["ignore_cost"] for e in bought)
    # 应买的各格取自游戏自己的货架（含删牌服务），两份流分别对它核对：每一格都卖掉了，各有一笔购买。
    for shelf, events in zip(fact["shelf"], (record, host), strict=True):
        assert shelf and not any(slot["stocked"] for slot in shelf)
        assert any(slot["type"] == "MerchantCardRemovalEntry" for slot in shelf)
        purchases = [(e["entry"]["$type"], e["entry"]["_cost"]) for e in events if e["kind"] == "merchant_purchase"]
        assert sorted(purchases) == sorted((slot["type"], slot["cost"]) for slot in shelf)
    # 删牌之后玩家选的那张牌是唯一的输入；自动买下的都不是。两遍删掉的都是选牌结果所指的那一张牌组实例。
    assert fact["record_inputs"] == ["choice_result"]
    assert [e["record_kind"] for e in host if e["kind"] == "input"] == ["choice_result"]
    (choice,) = [e for e in record if e["kind"] == "choice_result"]
    chosen = [card["DeckIndex"] for card in choice["result"]["deckCards"]]
    assert len(chosen) == 1
    assert fact["removed_deck_indexes"] == [chosen, chosen]
    assert fact["end_reason"] == "record_end"

    result = compare(variant)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("通过")
    assert f"merchant_purchase {len(bought)}" in result.stdout


def test_a_ware_short_of_gold_is_refused_without_a_step_and_the_replay_goes_on(shop: tuple[Path, dict]) -> None:
    out, facts = shop
    variant, fact = out / "gold-short", facts["gold_short"]
    # 买不起的那件不是候选动作；点它游戏判为金币不够，什么都不变。
    assert fact["target_offered"] is False
    assert fact["click_bought"] is False
    assert fact["gold_before_click"] == fact["gold_after_click"]
    # 宿主照样点一下（不算一步），再照记录买下一张牌；两边最后的金币相同，那件两边都还在货架上。
    inputs = [(e["record_kind"], e["how"], e["step"]) for e in host_events(variant) if e["kind"] == "input"]
    assert inputs == [("merchant_purchase", "refused", 0), ("merchant_purchase", "decision", 0)]
    assert fact["host_gold_at_end"] == fact["record_gold_at_end"]
    assert fact["target_stocked"] == [True, True]
    assert fact["end_reason"] == "record_end"

    result = compare(variant)

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("通过")
    assert "merchant_purchase 2" in result.stdout


def test_a_potion_with_full_slots_still_fails(shop: tuple[Path, dict]) -> None:
    out, facts = shop
    variant, fact = out / "potion-slots-full", facts["potion_slots_full"]
    assert fact["target_offered"] is False
    assert fact["click_bought"] is False
    assert fact["end_reason"] == "failure"
    assert "MerchantPotionEntry" in fact["failure"]

    result = compare(variant)

    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout.startswith("未通过")
    assert "宿主没能照记录走下去" in result.stdout


def test_the_lockstep_command_replays_a_record_and_its_capture_passes_the_comparer(shop: tuple[Path, dict], tmp_path: Path) -> None:
    out, facts = shop
    variant, fact = out / "opening", facts["opening"]
    assert fact["record_inputs"]
    capture, frames = tmp_path / "host.jsonl", tmp_path / "frames.txt"

    finished = subprocess.run(
        [str(HOST_BINARY), "lockstep", "--record", str(variant / "record"), "--until-seq", str(fact["until_seq"]),
         "--capture-out", str(capture), "--frames-out", str(frames)],
        capture_output=True, text=True, check=False, timeout=600,
    )  # fmt: skip

    assert finished.returncode == 0, finished.stderr
    assert "lockstep_end reason=record_end" in finished.stdout
    # 照记录走了几步，每一步一行帧哈希。
    hashes = frames.read_text(encoding="utf-8").splitlines()
    assert hashes and all(hashes)
    result = compare(variant, capture)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("通过")
