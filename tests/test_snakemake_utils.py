import argparse
import datetime
import json
import tempfile
from pathlib import Path
from subprocess import TimeoutExpired  # noqa: S404

import pytest

from resoterre import snakemake_utils


def test_merge_manifests():
    with tempfile.TemporaryDirectory() as tmp_dir:
        with Path(tmp_dir, "manifest1.txt").open("w") as f:
            f.write("file1\nfile2\nfile3\n")
        with Path(tmp_dir, "manifest2.txt").open("w") as f:
            f.write("file3\nfile4\n\nfile5\n")
        output_manifest = Path(tmp_dir, "merged_manifest.txt")
        snakemake_utils.merge_manifests(
            inputs=[Path(tmp_dir, "manifest1.txt"), Path(tmp_dir, "manifest2.txt")], output=output_manifest
        )
        with Path(output_manifest).open() as f:
            lines = f.read().splitlines()
        assert lines == ["file1", "file2", "file3", "file4", "file5"]


def test_merge_logs():
    with tempfile.TemporaryDirectory() as tmp_dir:
        with Path(tmp_dir, "log1.txt").open("w") as f:
            f.write("[DEBUG] (something) message\n[INFO] (something) message\n[WARNING] (something) message\n")
        with Path(tmp_dir, "log2.txt").open("w") as f:
            f.write("[DEBUG] (something else) message\n[INFO] (something else) message\n")
        output_manifest = Path(tmp_dir, "merged_manifest.txt")
        snakemake_utils.merge_logs(
            inputs=[Path(tmp_dir, "log1.txt"), Path(tmp_dir, "log2.txt")],
            output=output_manifest,
            search_patterns=["[WARNING]"],
            purge=True,
        )
        with Path(output_manifest).open() as f:
            lines = f.read().splitlines()
        assert not Path(tmp_dir, "log2.txt").exists()
        assert lines[2] == "[WARNING] (something) message"


def test_merge_logs_from_json_manifest():
    with tempfile.TemporaryDirectory() as tmp_dir:
        with Path(tmp_dir, "log1.txt").open("w") as f:
            f.write("[DEBUG] (something) message\n[INFO] (something) message\n[WARNING] (something) message\n")
        with Path(tmp_dir, "log2.txt").open("w") as f:
            f.write("[DEBUG] (something else) message\n[INFO] (something else) message\n")
        with Path(tmp_dir, "manifest_log1.json").open("w") as f:
            json.dump({"log_file": str(Path(tmp_dir, "log1.txt"))}, f)
        with Path(tmp_dir, "manifest_log2.json").open("w") as f:
            json.dump({"log_file": str(Path(tmp_dir, "log2.txt"))}, f)
        output_manifest = Path(tmp_dir, "merged_manifest.txt")
        snakemake_utils.merge_logs(
            inputs=[Path(tmp_dir, "manifest_log1.json"), Path(tmp_dir, "manifest_log2.json")],
            output=output_manifest,
            search_patterns=["[WARNING]"],
            purge=True,
            from_json_manifest=True,
        )
        with Path(output_manifest).open() as f:
            lines = f.read().splitlines()
        assert not Path(tmp_dir, "log2.txt").exists()
        assert lines[2] == "[WARNING] (something) message"


def test_decode_period_string():
    start_datetime, end_datetime = snakemake_utils.decode_period_string("2026010100_2026013123")
    assert start_datetime.year == 2026
    assert start_datetime.month == 1
    assert start_datetime.day == 1
    assert start_datetime.hour == 0
    assert end_datetime.year == 2026
    assert end_datetime.month == 1
    assert end_datetime.day == 31
    assert end_datetime.hour == 23


def test_split_period():
    start_datetime = datetime.datetime(2026, 1, 1, 0)
    end_datetime = datetime.datetime(2026, 1, 31, 23)
    period_strings = snakemake_utils.split_period(
        start_datetime=start_datetime, end_datetime=end_datetime, batch_size=32, datetime_format="%Y%m%d%H", hours=12
    )
    assert len(period_strings) == 2
    assert period_strings[0] == "2026010100_2026011612"
    assert period_strings[1] == "2026011700_2026020112"


def test_split_glob():
    with tempfile.TemporaryDirectory() as tmp_dir:
        for i in range(5):
            with Path(tmp_dir, f"file{i}.txt").open("w") as f:
                f.write(f"file {i}\n")
        file_paths = snakemake_utils.split_glob(
            search_path=Path(tmp_dir),
            glob_pattern="file*.txt",
            batch_size=2,
            output_directory=Path(tmp_dir, "manifests"),
            manifest_prefix="test",
        )
        assert len(file_paths) == 3
        assert set(file_paths[0]) == {Path(tmp_dir, "file0.txt"), Path(tmp_dir, "file1.txt")}
        assert set(file_paths[1]) == {Path(tmp_dir, "file2.txt"), Path(tmp_dir, "file3.txt")}
        assert set(file_paths[2]) == {Path(tmp_dir, "file4.txt")}
        assert Path(tmp_dir, "manifests", "test_00000000.txt").is_file()
        assert Path(tmp_dir, "manifests", "test_00000001.txt").is_file()
        assert Path(tmp_dir, "manifests", "test_00000002.txt").is_file()


def test_shell_script_args_from_config():
    args_str = snakemake_utils.shell_script_args_from_config(
        config={"start_datetime": "20260901T00:00:00", "end_datetime": "20260901T23:59:59", "extra": "value_extra"},
        keys=["start_datetime", "end_datetime"],
    )
    assert args_str == " --start_datetime 20260901T00:00:00 --end_datetime 20260901T23:59:59"


def test_parse_bool():
    assert snakemake_utils.parse_bool("true") is True
    assert snakemake_utils.parse_bool("True") is True
    assert snakemake_utils.parse_bool("1") is True
    assert snakemake_utils.parse_bool("yes") is True
    assert snakemake_utils.parse_bool("Yes") is True
    assert snakemake_utils.parse_bool("false") is False
    assert snakemake_utils.parse_bool("False") is False
    assert snakemake_utils.parse_bool("0") is False
    assert snakemake_utils.parse_bool("no") is False
    assert snakemake_utils.parse_bool("No") is False
    try:
        snakemake_utils.parse_bool("invalid")
    except argparse.ArgumentTypeError as e:
        assert str(e) == "Expected a boolean value, got: invalid"


def test_run_snakemake_missing_snakemake_file():
    with tempfile.TemporaryDirectory() as tmp_dir:
        snakemake_file = Path(tmp_dir, "Snakefile")
        with pytest.raises(FileNotFoundError):
            _ = snakemake_utils.run_snakemake(
                snakemake_file=snakemake_file,
                output_dir=Path(tmp_dir),
                num_cores=1,
            )


def test_run_snakemake():
    with tempfile.TemporaryDirectory() as tmp_dir:
        snakemake_file = Path(tmp_dir, "Snakefile")
        snakemake_file.write_text("""
rule all:
    input:
        "output.txt"

rule test:
    output:
        "output.txt"
    shell:
        "echo test > {output}"
""")
        result = snakemake_utils.run_snakemake(
            snakemake_file=snakemake_file,
            output_dir=Path(tmp_dir),
            num_cores=1,
        )
        assert result.returncode == 0
        assert Path(tmp_dir, "output.txt").is_file()


def test_run_snakemake_timeout():
    with tempfile.TemporaryDirectory() as tmp_dir:
        snakemake_file = Path(tmp_dir, "Snakefile")
        snakemake_file.write_text("""
rule all:
    input:
        "output.txt"

rule test:
    output:
        "output.txt"
    shell:
        "python -c 'import time; time.sleep(0.11)' && echo test > {output}"
""")
        with pytest.raises(TimeoutExpired):
            _ = snakemake_utils.run_snakemake(
                snakemake_file=snakemake_file,
                output_dir=Path(tmp_dir),
                num_cores=1,
                timeout=0.1,
            )
