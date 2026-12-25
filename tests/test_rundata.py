"""Reading a run while it is written."""

from polar.rundata import RunData


def test_new_lines_and_a_file_that_becomes_shorter(tmp_path):
    f = tmp_path / "metrics.jsonl"
    f.write_text('{"update": 1}\n{"update": 2}\n{"upd')
    run = RunData(tmp_path)
    assert [m["update"] for m in run.metrics] == [1, 2]
    f.write_text('{"update": 1}\n{"update": 2}\n{"update": 3}\n')
    assert run.refresh() and [m["update"] for m in run.metrics] == [1, 2, 3]
    f.write_text('{"update": 1}\n{"update": 2}\n')
    assert run.refresh() and [m["update"] for m in run.metrics] == [1, 2]
    assert not run.refresh()
