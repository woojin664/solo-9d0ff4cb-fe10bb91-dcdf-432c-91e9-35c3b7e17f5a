"""核心逻辑测试：追加段、退役终态、盘点快照、相邻段归并、失败回退、段回收。"""

import json
import os
import threading
import time

import pytest

from tape_library.core import CloseWriteError, MergeWriteError, TapeError, TapeLibrary
from tape_library.seed import seed_demo_data


def seg(lib):
    return lib._segments()


def entries(lib, s):
    return lib._read_segment_entries(s)


def all_entries(lib):
    out = []
    for s in seg(lib):
        out.extend(entries(lib, s))
    return sorted(out, key=lambda e: e["seq"])


def test_lookup_and_history(seeded):
    tape = seeded.get_tape("TAPE-0002")
    assert tape["status"] == "placed"
    assert tape["shelf"] == "A-04-03"
    assert [h["shelf"] for h in tape["history"]] == ["A-02-01", "A-04-02", "A-04-03"]
    assert seeded.get_tape("NOPE") is None


def test_merge_keeps_current_location_and_drops_overwritten_history(seeded):
    before = seeded.get_tape("TAPE-0002")
    s = seg(seeded)
    seeded.merge_adjacent(s[0]["id"], s[1]["id"])
    after = seeded.get_tape("TAPE-0002")
    # 当前库位不变；段 1 中已被段 4 覆盖的旧库位 A-02-01 被删除
    assert after["shelf"] == before["shelf"] == "A-04-03"
    assert [h["seq"] for h in after["history"]] == [33, 36]
    # 未被覆盖的历史位置仍保留
    assert seeded.get_tape("TAPE-0007")["history"][0]["shelf"] == "C-05-01"




def test_append_only_and_retirement_terminal(seeded):
    before = all_entries(seeded)
    seeded.place("TAPE-0006", "E-02-01", "值班员")
    after = all_entries(seeded)
    assert len(after) == len(before) + 1
    # 旧文件内容原样保留，新条目追加在当前写入段末尾
    for old in before:
        assert old in after
    active = [s for s in seg(seeded) if s["status"] == "active"][-1]
    assert entries(seeded, active)[-1]["shelf"] == "E-02-01"

    assert seeded.get_tape("TAPE-0008")["status"] == "retired"
    assert seeded.get_tape("TAPE-0008")["shelf"] is None
    with pytest.raises(TapeError):
        seeded.place("TAPE-0008", "A-01-01")
    with pytest.raises(TapeError):
        seeded.retire("TAPE-0008")


def test_retire_requires_existing(seeded):
    with pytest.raises(TapeError):
        seeded.retire("UNKNOWN-TAPE")


def test_inventory_snapshot_does_not_copy(seeded):
    before_segments = {s["id"]: entries(seeded, s) for s in seg(seeded)}
    inv = seeded.start_inventory("值班员")
    # 开始盘点只封存写入段并记录段引用，不产生目录副本
    snap = json.loads((seeded.inventories_dir / inv["id"] / "snapshot.json").read_text())
    assert set(snap) == {"inventory_id", "created_at", "operator", "segment_ids", "max_seq", "expected_count", "note"}
    assert "entries" not in snap
    assert set(snap["segment_ids"]) == {s["id"] for s in seg(seeded) if s["status"] == "sealed"}
    # 原有段文件内容逐字节未变
    after_segments = {s["id"]: entries(seeded, s) for s in seg(seeded)}
    for seg_id, old_entries in before_segments.items():
        assert after_segments[seg_id] == old_entries
    assert seeded.get_inventory(inv["id"])["status"] == "open"


def test_inventory_lookup_uses_start_state(seeded):
    inv = seeded.start_inventory("值班员")
    lookup = seeded.snapshot_lookup(inv["id"], "TAPE-0003")
    assert lookup["snapshot_shelf"] == "C-02-03"
    # 盘点期间的移架不会改变开始目录
    seeded.place("TAPE-0003", "Z-99-01", "值班员")
    lookup = seeded.snapshot_lookup(inv["id"], "TAPE-0003")
    assert lookup["snapshot_shelf"] == "C-02-03"
    assert lookup["current"]["shelf"] == "Z-99-01"
    # 退役磁带在开始目录中即为退役
    lookup = seeded.snapshot_lookup(inv["id"], "TAPE-0013")
    assert lookup["retired_at_start"] is True
    assert lookup["snapshot_shelf"] is None


def test_inventory_found_reports_relocated_and_missing(seeded):
    inv = seeded.start_inventory("值班员")
    # 盘点期间把 TAPE-0003 从 C-02-03 移走
    seeded.place("TAPE-0003", "C-09-09", "值班员")
    rec = seeded.check_inventory(inv["id"], "TAPE-0003", True, "值班员")
    assert rec["result"] == "relocated"
    assert rec["expected_shelf"] == "C-02-03"
    assert rec["current_shelf"] == "C-09-09"

    rec = seeded.check_inventory(inv["id"], "TAPE-0001", True, "值班员")
    assert rec["result"] == "found"

    rec = seeded.check_inventory(inv["id"], "TAPE-0002", False, "值班员")
    assert rec["result"] == "missing"

    with pytest.raises(TapeError):
        seeded.check_inventory(inv["id"], "TAPE-9999", False, "值班员")


def test_inventory_continues_while_open_then_close_blocks(seeded):
    inv = seeded.start_inventory("值班员")
    progress = seeded.inventory_progress(inv["id"])
    assert progress["closed"] is False
    assert progress["stats"]["total"] > 0
    seeded.place("TAPE-0021X", "B-12-01", "值班员")
    # 目录外扫描仍可登记
    seeded.check_inventory(inv["id"], "TAPE-0021X", True, "值班员")
    seeded.close_inventory(inv["id"])
    with pytest.raises(TapeError):
        seeded.check_inventory(inv["id"], "TAPE-0001", True, "值班员")
    with pytest.raises(TapeError):
        seeded.snapshot_lookup(inv["id"], "TAPE-0001")


def test_merge_removes_overwritten_entries(seeded):
    s = seg(seeded)
    left, right = s[0]["id"], s[1]["id"]
    old_live = seeded._effective(seeded._live_entries_locked())
    eligible_before = len(entries(seeded, s[0])) + len(entries(seeded, s[1]))
    result = seeded.merge_adjacent(left, right)
    merged_seg = next(x for x in seg(seeded) if x["id"] == result["merged_id"])
    merged_entries = entries(seeded, merged_seg)
    assert len(merged_entries) == result["kept_count"]
    assert result["kept_count"] < eligible_before
    assert result["dropped_count"] == eligible_before - result["kept_count"]

    new_live = seeded._effective(seeded._live_entries_locked())
    old_view = {b: (v["status"], v["shelf"]) for b, v in old_live.items()}
    new_view = {b: (v["status"], v["shelf"]) for b, v in new_live.items()}
    assert new_view == old_view  # 解析结果完全等价
    # 旧段被回收（无盘点保护）
    assert result["reclaimed"] == [left, right]
    for old_id in (left, right):
        assert not (seeded.segments_dir / f"{old_id}.jsonl").exists()
    assert seeded.get_tape("TAPE-0003")["shelf"] == "C-02-03"


def test_merge_never_revives_retired_tape(seeded):
    # TAPE-0013 在段 1 中有库位，退役记录也在段 1，位于被归并的段内
    s = seg(seeded)
    retired_before = {
        b for b, v in seeded._effective(seeded._live_entries_locked()).items() if v["status"] == "retired"
    }
    seeded.merge_adjacent(s[0]["id"], s[1]["id"])
    after = seeded._effective(seeded._live_entries_locked())
    for barcode in retired_before:
        assert after[barcode]["status"] == "retired", barcode
        assert after[barcode]["shelf"] is None
    # TAPE-0013 的旧库位记录不应留在归并结果里
    merged = next(x for x in seg(seeded) if x["status"] == "sealed")
    text = " ".join(e.get("shelf") or "" for e in entries(seeded, merged))
    assert "B-07-02" not in text


def test_merge_requires_adjacent(seeded):
    s = seg(seeded)
    with pytest.raises(TapeError):
        seeded.merge_adjacent(s[0]["id"], s[2]["id"])


def test_merge_active_seals_it(seeded):
    s = seg(seeded)
    active = [x for x in s if x["status"] == "active"][0]
    prev = s[s.index(active) - 1]
    result = seeded.merge_adjacent(prev["id"], active["id"])
    # 归并写入段前会先封存它，并留下一个空的新写入段
    actives = [x for x in seg(seeded) if x["status"] == "active"]
    assert len(actives) == 1
    assert actives[0]["entry_count"] == 0
    assert result["merged_id"] not in {x["id"] for x in actives}


def test_merge_failure_keeps_original_segments_and_new_records(seeded):
    s = seg(seeded)
    snapshot_before = {x["id"]: entries(seeded, x) for x in s}
    seeded.place("TAPE-0006", "E-02-01", "值班员")
    snapshot_with_new = {x["id"]: entries(seeded, x) for x in s}
    with pytest.raises(MergeWriteError):
        seeded.merge_adjacent(s[0]["id"], s[1]["id"], simulate_failure=True)
    s_after = seg(seeded)
    assert [x["id"] for x in s_after] == [x["id"] for x in s]
    for seg_id, exp in snapshot_with_new.items():
        assert entries(seeded, s_after[[x["id"] for x in s_after].index(seg_id)]) == exp
    assert seeded.get_tape("TAPE-0006")["shelf"] == "E-02-01"
    # 没有留下半成品文件
    assert not list(seeded.segments_dir.glob("*.tmp"))


def test_merge_failure_during_active_merge_keeps_active(seeded):
    s = seg(seeded)
    active = s[-1]
    with pytest.raises(MergeWriteError):
        seeded.merge_adjacent(s[-2]["id"], active["id"], simulate_failure=True)
    # 封存动作已发生，但写入段和记录都还在
    active_now = [x for x in seg(seeded) if x["status"] == "active"]
    assert len(active_now) == 1
    assert seeded.get_tape("TAPE-0002")["shelf"] == "A-04-03"


def test_merge_keeps_snapshot_segments_until_inventory_closes(seeded):
    inv = seeded.start_inventory("值班员")
    s = seg(seeded)
    # 盘点开始后封存了写入段，再新建空写入段
    left, right = s[0]["id"], s[1]["id"]
    protected = seeded._protected_dir(inv["id"])
    # 开始盘点时用硬链接保护段文件：不复制内容（同 inode）
    for seg_id in (left, right):
        assert os.path.samefile(seeded.segments_dir / f"{seg_id}.jsonl", protected / f"{seg_id}.jsonl")
    result = seeded.merge_adjacent(left, right)
    # 旧段文件可回收；盘点通过 inventories/<id>/protected 下的硬链接仍能读开始目录
    assert set(result["reclaimed"]) == {left, right}
    for old_id in (left, right):
        assert not (seeded.segments_dir / f"{old_id}.jsonl").exists()
        assert (seeded._protected_dir(inv["id"]) / f"{old_id}.jsonl").exists()
    lookup = seeded.snapshot_lookup(inv["id"], "TAPE-0001")
    assert lookup["snapshot_shelf"] == "A-01-01"
    seeded.close_inventory(inv["id"])
    assert not (seeded._protected_dir(inv["id"])).exists()
    rebuilt = TapeLibrary(seeded.root)  # 模拟重启
    gced = rebuilt.collect_garbage()
    assert gced == []
    lookup_after = rebuilt.get_tape("TAPE-0001")
    assert lookup_after["shelf"] == "A-01-01"
    # 重新打开后目录解析仍一致
    assert rebuilt.get_tape("TAPE-0001")["shelf"] == "A-01-01"


def test_symlink_fallback_keeps_segments_until_close(seeded):
    """跨文件系统无法硬链接时退化为软链接，原段保留到盘点结束，快照仍可读。"""
    inv = seeded.start_inventory("值班员")
    s = seg(seeded)
    pdir = seeded._protected_dir(inv["id"])
    for seg_id in inv["snapshot"]["segment_ids"]:
        dst = pdir / f"{seg_id}.jsonl"
        dst.unlink()
        os.symlink(seeded.segments_dir / dst.name, dst)
    result = seeded.merge_adjacent(s[0]["id"], s[1]["id"])
    assert result["reclaimed"] == []
    assert seeded.snapshot_lookup(inv["id"], "TAPE-0001")["snapshot_shelf"] == "A-01-01"
    closed = seeded.close_inventory(inv["id"])
    assert set(closed["reclaimed"]) == {s[0]["id"], s[1]["id"]}
    for seg_id in (s[0]["id"], s[1]["id"]):
        assert not (seeded.segments_dir / f"{seg_id}.jsonl").exists()


def test_inventory_snapshot_survives_restart_and_gc(seeded):
    inv = seeded.start_inventory("值班员")
    s = seg(seeded)
    seeded.merge_adjacent(s[0]["id"], s[1]["id"])
    seeded.collect_garbage()
    reopened = TapeLibrary(seeded.root)
    lookup = reopened.snapshot_lookup(inv["id"], "TAPE-0002")
    assert lookup["snapshot_shelf"] == "A-04-03"
    progress = reopened.inventory_progress(inv["id"])
    assert len(progress["expected"]) == inv["expected_count"]


def test_inventory_expected_uses_fence_not_new_records(seeded):
    inv = seeded.start_inventory("值班员")
    seeded.place("TAPE-0022", "F-01-01", "值班员")  # 开始盘点后新增条码
    seeded.retire("TAPE-0003", "值班员", "")
    progress = seeded.inventory_progress(inv["id"])
    expected_barcodes = {r["barcode"] for r in progress["expected"]}
    assert "TAPE-0022" not in expected_barcodes
    # TAPE-0003 开始盘点时在架，仍应列入预期，扫描时记为盘点期间退役
    row = next(r for r in progress["expected"] if r["barcode"] == "TAPE-0003")
    rec = seeded.check_inventory(inv["id"], "TAPE-0003", True, "值班员")
    assert rec["result"] == "retired_since"


def test_restart_recovers_state(seeded):
    seeded.place("TAPE-0006", "E-02-01", "值班员")
    reopened = TapeLibrary(seeded.root)
    assert reopened.get_tape("TAPE-0006")["shelf"] == "E-02-01"
    # 重启后继续追加序号，不重复
    entry = reopened.place("TAPE-0005", "A-12-03", "值班员")
    assert entry["seq"] == seeded._state["last_seq"] + 1
    ids = [e["seq"] for e in all_entries(reopened)]
    assert len(ids) == len(set(ids))


def test_concurrent_place_during_merge_slow(seeded):
    s = seg(seeded)
    results = {}

    def do_merge():
        try:
            results["merge"] = seeded.merge_adjacent(s[0]["id"], s[1]["id"], delay_seconds=0.35)
        except Exception as exc:  # noqa: BLE001
            results["merge_error"] = exc

    t = threading.Thread(target=do_merge)
    t.start()
    time.sleep(0.1)
    # 归并写盘期间的值班登记应立即完成（锁只在提交时短暂持有）
    start = time.monotonic()
    seeded.place("TAPE-0006", "E-02-01", "值班员")
    elapsed = time.monotonic() - start
    t.join()
    assert elapsed < 0.3, elapsed
    assert "merge" in results
    assert seeded.get_tape("TAPE-0006")["shelf"] == "E-02-01"


def test_compaction_drops_old_retire_record(seeded):
    """同一磁带出现更晚的退役记录时，段内旧退役记录应被删除。"""
    s = seg(seeded)
    # 段 3 中 TAPE-0014 的库位 seq 31 早于退役 seq 32 → 保留；拼接后不会复活退役带。
    selected_old = seeded._read_segment_entries(s[2])
    all_live = seeded._live_entries_locked()
    kept = seeded.compact_entries(selected_old, all_live)
    kept_keys = {(e["barcode"], e["seq"]) for e in kept}
    for e in selected_old:
        if e["type"] != "retire":
            continue
        newer_retires = [
            x for x in all_live
            if x["barcode"] == e["barcode"] and x["type"] == "retire" and x["seq"] > e["seq"]
        ]
        if newer_retires:
            assert (e["barcode"], e["seq"]) not in kept_keys


def test_seal_empty_rejected_and_new_write_segment(seeded):
    seeded.seal_active()
    segs = seg(seeded)
    assert segs[-1]["status"] == "active"
    assert segs[-1]["entry_count"] == 0
    with pytest.raises(TapeError):
        seeded.seal_active()
    assert seeded.place("TAPE-0023", "G-01-01", "值班员")["seq"] > 0


def test_legacy_retire_before_location_in_history(seeded):
    # 即使历史里旧库位记录排在退役记录之前，解析仍为退役
    tape = seeded.get_tape("TAPE-0013")
    assert [h["type"] for h in tape["history"]] == ["location", "retire"]
    assert tape["status"] == "retired"


# ------------------------------------------------------------------ 结束盘点结果固化


def _do_partial_inventory(lib):
    """开始盘点、制造重复扫描 / 未扫 / 目录外扫描，并归并回收开始目录的旧段。"""
    inv = lib.start_inventory("值班员")
    # 同一条码扫两次：必须以最后一次扫描为准
    lib.check_inventory(inv["id"], "TAPE-0001", True, "值班员")
    lib.check_inventory(inv["id"], "TAPE-0001", False, "值班员")
    lib.check_inventory(inv["id"], "TAPE-0002", True, "值班员")
    # 目录外条码
    lib.place("TAPE-0021X", "B-12-01", "值班员")
    lib.check_inventory(inv["id"], "TAPE-0021X", True, "值班员", "货架多出的带")
    # 归并并回收开始目录引用的旧段
    s = seg(lib)
    lib.merge_adjacent(s[0]["id"], s[1]["id"])
    return inv


def test_close_persists_full_result_including_pending_and_extras(seeded):
    inv = _do_partial_inventory(seeded)
    inv_id = inv["id"]
    open_progress = seeded.inventory_progress(inv_id)
    assert open_progress["stats"]["pending"] > 0

    result = seeded.close_inventory(inv_id)
    assert result["inventory"]["status"] == "closed"

    result_file = seeded.inventories_dir / inv_id / "result.json"
    payload = json.loads(result_file.read_text(encoding="utf-8"))
    assert payload["inventory_id"] == inv_id
    assert {r["barcode"] for r in payload["expected"]} == {
        r["barcode"] for r in open_progress["expected"]
    }
    # 从未扫描的条码仍标为未盘
    pending = {r["barcode"] for r in payload["expected"] if r["status"] == "pending"}
    assert pending, "应当存在未扫描条码"
    # 每个条码以最后一次扫描为准：TAPE-0001 最后登记的是“未见”
    row_1 = next(r for r in payload["expected"] if r["barcode"] == "TAPE-0001")
    assert row_1["status"] == "missing"
    # 目录外扫描单列
    assert [e["barcode"] for e in payload["extras"]] == ["TAPE-0021X"]

    # 结束后页面/API 用的进度直接来自固化结果，未盘条码不再消失
    closed_progress = seeded.inventory_progress(inv_id)
    assert closed_progress["closed"] is True
    assert len(closed_progress["expected"]) == open_progress["stats"]["total"]
    assert closed_progress["stats"]["pending"] == open_progress["stats"]["pending"]
    assert closed_progress["extras"][0]["barcode"] == "TAPE-0021X"


def test_closed_result_survives_merge_gc_catalog_changes_and_restart(seeded):
    inv = _do_partial_inventory(seeded)
    inv_id = inv["id"]
    seeded.close_inventory(inv_id)
    before = seeded.inventory_progress(inv_id)

    # 结束后继续归并 / 回收 / 改目录
    s = seg(seeded)
    if len(s) >= 2:
        seeded.merge_adjacent(s[0]["id"], s[1]["id"])
    seeded.collect_garbage()
    seeded.place("TAPE-0001", "Z-01-01", "值班员")
    seeded.place("TAPE-NEW-1", "Z-02-02", "值班员")

    # 重启：开始目录的旧段已不在，结果仍是同一份
    reopened = TapeLibrary(seeded.root)
    after = reopened.inventory_progress(inv_id)
    assert after["closed"] is True
    assert after["expected"] == before["expected"]
    assert after["extras"] == before["extras"]
    assert after["stats"] == before["stats"]
    # 快照保护目录已解除
    assert not reopened._protected_dir(inv_id).exists()


def test_close_simulated_failure_keeps_inventory_open_and_snapshot_readable(seeded):
    inv = _do_partial_inventory(seeded)
    inv_id = inv["id"]
    protected = seeded._protected_dir(inv_id)
    protected_before = sorted(p.name for p in protected.iterdir())
    assert protected_before

    with pytest.raises(CloseWriteError):
        seeded.close_inventory(inv_id, simulate_failure=True)

    # 盘点保持进行中
    assert seeded.get_inventory(inv_id)["status"] == "open"
    # 保护链接一个没少，开始目录仍可读
    assert sorted(p.name for p in protected.iterdir()) == protected_before
    assert seeded.snapshot_lookup(inv_id, "TAPE-0001")["snapshot_shelf"] == "A-01-01"
    # 没有结果文件、没有半成品临时文件
    assert not (seeded.inventories_dir / inv_id / "result.json").exists()
    assert not list(seeded.inventories_dir.glob("*/*.tmp"))
    # 已有扫描照常可见，仍可补扫
    progress = seeded.inventory_progress(inv_id)
    assert next(r for r in progress["expected"] if r["barcode"] == "TAPE-0002")["status"] == "found"
    seeded.check_inventory(inv_id, "TAPE-0003", True, "值班员")
    # 重试结束成功
    ok = seeded.close_inventory(inv_id)
    assert ok["inventory"]["status"] == "closed"
    assert json.loads((seeded.inventories_dir / inv_id / "result.json").read_text())["stats"]


def test_close_result_write_failure_rolls_back(seeded, monkeypatch):
    inv = _do_partial_inventory(seeded)
    inv_id = inv["id"]
    protected = seeded._protected_dir(inv_id)
    protected_before = sorted(p.name for p in protected.iterdir())

    real_write = seeded._write_json_atomic

    def failing_write(path, payload):
        if path == seeded._result_path(inv_id):
            raise OSError("磁盘已满（模拟）")
        return real_write(path, payload)

    monkeypatch.setattr(seeded, "_write_json_atomic", failing_write)
    with pytest.raises(CloseWriteError):
        seeded.close_inventory(inv_id)

    assert seeded.get_inventory(inv_id)["status"] == "open"
    assert sorted(p.name for p in protected.iterdir()) == protected_before
    assert seeded.snapshot_lookup(inv_id, "TAPE-0001")["snapshot_shelf"] == "A-01-01"
    assert not list(seeded.inventories_dir.glob("*/*.tmp"))
    # 恢复写盘后重试成功
    monkeypatch.undo()
    ok = seeded.close_inventory(inv_id)
    assert ok["inventory"]["status"] == "closed"


def test_close_state_write_failure_keeps_inventory_open(seeded, monkeypatch):
    inv = _do_partial_inventory(seeded)
    inv_id = inv["id"]
    protected = seeded._protected_dir(inv_id)
    protected_before = sorted(p.name for p in protected.iterdir())

    real_save = seeded._save_state

    def failing_save(state=None):
        # 只让结束盘点那一次 state.json 提交失败
        failing_save.calls += 1
        if failing_save.calls == 1:
            raise OSError("state.json 写入失败（模拟）")
        return real_save(state)

    failing_save.calls = 0
    monkeypatch.setattr(seeded, "_save_state", failing_save)
    with pytest.raises(CloseWriteError):
        seeded.close_inventory(inv_id)

    # 内存与磁盘上的状态都仍是进行中；保护链接未解除
    assert seeded.get_inventory(inv_id)["status"] == "open"
    on_disk = json.loads(seeded.state_path.read_text(encoding="utf-8"))
    disk_inv = next(i for i in on_disk["inventories"] if i["id"] == inv_id)
    assert disk_inv["status"] == "open"
    assert sorted(p.name for p in protected.iterdir()) == protected_before
    # 已有扫描仍可见，可补扫、可重试
    seeded.check_inventory(inv_id, "TAPE-0004", True, "值班员")
    monkeypatch.undo()
    ok = seeded.close_inventory(inv_id)
    assert ok["inventory"]["status"] == "closed"


def test_failed_close_survives_restart(seeded):
    inv = _do_partial_inventory(seeded)
    inv_id = inv["id"]
    with pytest.raises(CloseWriteError):
        seeded.close_inventory(inv_id, simulate_failure=True)

    reopened = TapeLibrary(seeded.root)
    assert reopened.get_inventory(inv_id)["status"] == "open"
    # 重启后开始目录仍可读、已有扫描仍在、仍可补扫并结束
    assert reopened.snapshot_lookup(inv_id, "TAPE-0001")["snapshot_shelf"] == "A-01-01"
    progress = reopened.inventory_progress(inv_id)
    assert next(r for r in progress["expected"] if r["barcode"] == "TAPE-0002")["status"] == "found"
    reopened.check_inventory(inv_id, "TAPE-0005", True, "值班员")
    ok = reopened.close_inventory(inv_id)
    assert ok["inventory"]["status"] == "closed"
    # 再重启，固化结果不变
    again = TapeLibrary(seeded.root)
    assert again.inventory_progress(inv_id)["closed"] is True
