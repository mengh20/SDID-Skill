#!/usr/bin/env python3
"""
SQL Executor for synth-control skill.

Steals DDC cookie from local browser, submits a SQL query to
bigdata.xiaojukeji.com, polls until completion, fetches results,
and saves them as a CSV file.

Returns the path to the generated CSV.
"""

import base64
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://bigdata.xiaojukeji.com"
EXEC_QUEUE = "root.zhinengpingtai_dps_det"
MAX_WAIT_MINUTES = 180
POLL_INTERVAL_SECONDS = 60


def get_cookie():
    """Steal DDC cookie from local browser using get_ddc_cookie.py."""
    script_dir = Path(__file__).resolve().parent
    cookie_script = script_dir / "get_ddc_cookie.py"
    result = subprocess.run(
        [sys.executable, str(cookie_script), "--json"],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        print("ERROR: Failed to get DDC cookie. Make sure you are logged into bigdata in Chrome/Edge.",
              file=sys.stderr)
        sys.exit(1)
    data = json.loads(result.stdout.strip())
    return data["cookie"], data.get("mail_user", "")


def submit_sql(sql, cookie, mail_user, alias="synth_control_query"):
    """Submit a SQL query and return the task ID."""
    sql_b64 = base64.b64encode(sql.encode()).decode()
    payload = {
        "sql": sql_b64,
        "mailUser": mail_user,
        "cnAlias": alias,
        "downFilename": "",
        "templateId": 0,
        "execQueue": EXEC_QUEUE,
        "dataType": 7,
        "receiveModeList": [],
    }
    url = f"{BASE_URL}/ddc_det/v2/sql_edit/execute"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={
            "accept": "application/json, text/plain, */*",
            "content-type": "application/json;charset=UTF-8",
            "cookie": cookie,
            "referer": f"{BASE_URL}/ddc_fetch_tools/sql.html",
            "x-requested-with": "XMLHttpRequest",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        result = json.loads(resp.read().decode())
    data = result.get("data") or {}
    task_id = data.get("taskId")
    if not task_id:
        print(f"ERROR: Failed to submit SQL. Response: {json.dumps(result, ensure_ascii=False)[:500]}", file=sys.stderr)
        sys.exit(1)
    print(f"SQL task submitted. Task ID: {task_id}")
    return task_id


def poll_task(task_id, cookie):
    """Poll task status until completion or timeout."""
    url = f"{BASE_URL}/ddc_det/v2/tasks/execLog?taskId={task_id}"
    req = urllib.request.Request(
        url,
        headers={
            "accept": "application/json, text/plain, */*",
            "cookie": cookie,
            "referer": f"{BASE_URL}/ddc_fetch_tools/sql.html",
            "x-requested-with": "XMLHttpRequest",
        },
    )
    start = time.time()
    iteration = 0
    while True:
        iteration += 1
        elapsed = (time.time() - start) / 60
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode())
        data = result.get("data", {})
        status = data.get("status")
        progress = data.get("progress", "")
        status_text = {"4": "success", "3": "failed", "5": "cancelled"}.get(status, "running")
        print(f"  [{iteration}] {elapsed:.1f}m elapsed, status={status_text}, progress={progress}")
        if status in ("3", "4", "5"):
            if status == "4":
                print("Task completed successfully.")
                return
            else:
                print(f"ERROR: Task ended with status={status_text}", file=sys.stderr)
                sys.exit(1)
        if elapsed >= MAX_WAIT_MINUTES:
            print(f"ERROR: Timed out after {MAX_WAIT_MINUTES} minutes.", file=sys.stderr)
            sys.exit(1)
        print(f"  Waiting {POLL_INTERVAL_SECONDS}s...")
        time.sleep(POLL_INTERVAL_SECONDS)


def fetch_results(task_id, cookie, output_dir, columns=None):
    """Fetch wrapped result, parse, and save as CSV.

    If columns is provided, expects pipe-delimited rows (Strategy 3 format).
    Otherwise expects JSON-wrapped result (Strategy 1/2 format).
    """
    url = f"{BASE_URL}/ddc_det/v2/tasks/{task_id}/result?pageIndex=1&pageSize=1"
    req = urllib.request.Request(
        url,
        headers={
            "accept": "application/json, text/plain, */*",
            "cookie": cookie,
            "referer": f"{BASE_URL}/ddc_fetch_tools/sql.html",
            "x-requested-with": "XMLHttpRequest",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        result = json.loads(resp.read().decode())
    content = result.get("data", {}).get("result", {}).get("previewContent", "")
    if not content:
        print("ERROR: No content in result.", file=sys.stderr)
        sys.exit(1)

    if columns is not None:
        # Strategy 3 (pipe-delimited): rows separated by ~~~ROW~~~, columns by |
        rows_raw = content.strip().split("~~~ROW~~~")
        rows_data = []
        for row in rows_raw:
            if row.strip():
                vals = row.strip().split("|")
                if len(vals) == len(columns):
                    rows_data.append(dict(zip(columns, vals)))
        print(f"Parsed {len(rows_data)} rows (pipe-delimited), {len(columns)} columns: {columns}")
    else:
        # Strategy 1/2 (JSON): first tab-delimited field is a JSON array
        raw_json = content.strip().split("\t")[0]
        rows_data = json.loads(raw_json)
        if not isinstance(rows_data, list) or len(rows_data) == 0:
            print("ERROR: Unexpected result format.", file=sys.stderr)
            sys.exit(1)
        columns = list(rows_data[0].keys())
        print(f"Parsed {len(rows_data)} rows, {len(columns)} columns: {columns}")

    if not rows_data:
        print("ERROR: No rows parsed from result.", file=sys.stderr)
        sys.exit(1)

    csv_path = os.path.join(output_dir, "sql_result.csv")
    with open(csv_path, "w") as f:
        f.write(",".join(columns) + "\n")
        for row in rows_data:
            vals = [str(row.get(c, "")) for c in columns]
            f.write(",".join(vals) + "\n")
    print(f"Results saved to {csv_path} ({len(rows_data)} rows, {len(columns)} columns)")
    return csv_path


def _parse_sql_select(sql):
    """Parse a simple SELECT query to extract column list and FROM table name.

    Returns (columns, from_table) or raises ValueError on failure.
    Handles: SELECT col1, col2, ... FROM table ...
    """
    sql_stripped = sql.strip()
    m = re.match(
        r"SELECT\s+(.+?)\s+FROM\s+([^\s;()]+)",
        sql_stripped,
        re.IGNORECASE | re.DOTALL,
    )
    if not m:
        raise ValueError(f"Cannot parse SELECT/FROM from SQL: {sql[:100]}")
    col_part = m.group(1).strip()
    from_table = m.group(2).strip()
    columns = []
    for c in col_part.split(","):
        c = c.strip()
        # Strip optional trailing alias: "col AS alias" -> "col"
        c = re.split(r"\s+AS\s+", c, flags=re.IGNORECASE)[0].strip()
        # Strip backtick/quote wrappers
        c = c.strip("`\"'")
        # Skip DISTINCT keyword prefix
        c = re.sub(r"^\s*DISTINCT\s+", "", c, flags=re.IGNORECASE)
        if c and c != "*":
            columns.append(c)
    if not columns:
        raise ValueError(f"No explicit columns found in SELECT: {sql[:100]}")
    return columns, from_table


def _submit_and_wait(wrapped_sql, cookie, mail_user, alias):
    """Submit a SQL query and wait for completion; returns task_id or None on syntax error."""
    try:
        task_id = submit_sql(wrapped_sql, cookie, mail_user, alias=alias)
    except SystemExit:
        return None
    print("Polling for task completion...")
    poll_task(task_id, cookie)
    return task_id


def _execute_sql_v1(sql_clean, cookie, mail_user):
    """Strategy 1: to_json(collect_list(struct(*))) wrapped with subquery."""
    wrapped = (
        "SELECT to_json(collect_list(struct(*))) AS _json_result "
        f"FROM ({sql_clean}) _synth_control_data"
    )
    print(f"  [Strategy 1] to_json + collect_list(struct(*)) + subquery")
    task_id = _submit_and_wait(wrapped, cookie, mail_user, alias="synth_control_v1")
    if task_id is None:
        print("  [Strategy 1] failed (syntax error), trying Strategy 2...")
    return task_id


def _execute_sql_v2(sql_clean, cookie, mail_user):
    """Strategy 2: collect_list(struct(col1, col2, ...)) directly on table (no subquery).

    Falls back when the platform does not support struct(*) or subqueries inside
    collect_list. Parses the original SQL to extract table and column names.
    """
    try:
        columns, from_table = _parse_sql_select(sql_clean)
    except ValueError as e:
        print(f"  [Strategy 2] cannot parse SQL: {e}")
        return None

    # Use named_struct to preserve original column names in JSON output
    ns_args = ", ".join(f"'{c}',{c}" for c in columns)
    wrapped = (
        f"SELECT collect_list(named_struct({ns_args})) AS r "
        f"FROM {from_table}"
    )
    print(f"  [Strategy 2] collect_list(named_struct(...)) FROM {from_table}")
    task_id = _submit_and_wait(wrapped, cookie, mail_user, alias="synth_control_v2")
    if task_id is None:
        print("  [Strategy 2] also failed.")
    return task_id


def _execute_sql_v3(sql_clean, cookie, mail_user):
    """Strategy 3: COLLECT_SET + CONCAT_WS wrapping (Hive-compatible fallback).

    Uses COLLECT_SET (Hive 0.12+) instead of collect_list, and CONCAT_WS
    with a unique row separator (~~~ROW~~~) to avoid the bigdata preview API
    splitting on newlines. Column delimiter is |.

    Returns (task_id, columns) or (None, None) on failure.
    """
    try:
        columns, from_table = _parse_sql_select(sql_clean)
    except ValueError as e:
        print(f"  [Strategy 3] cannot parse SQL: {e}")
        return None, None

    # Build CONCAT_WS to concatenate all columns into a pipe-delimited string
    cast_cols = []
    for c in columns:
        # Wrap column in backticks to handle reserved words
        cast_cols.append(f"CAST(`{c}` AS STRING)")
    concat_inner = ", ".join(cast_cols)

    wrapped = (
        f"SELECT CONCAT_WS('~~~ROW~~~', COLLECT_SET(CONCAT_WS('|', {concat_inner}))) AS r "
        f"FROM {from_table}"
    )
    print(f"  [Strategy 3] COLLECT_SET + CONCAT_WS FROM {from_table}")
    task_id = _submit_and_wait(wrapped, cookie, mail_user, alias="synth_control_v3")
    if task_id is None:
        print("  [Strategy 3] also failed.")
        return None, None
    return task_id, columns


def execute_sql(sql, output_dir):
    """Full flow: wrap SQL → cookie → submit → poll → fetch → return CSV path.

    Uses multi-strategy SQL wrapping to bypass the 100-row preview limit:
      1) to_json(collect_list(struct(*))) FROM (subquery)  -- original approach
      2) collect_list(struct(col1, col2, ...)) FROM table   -- fallback for platforms
         that reject subqueries inside collect_list
      3) COLLECT_SET + CONCAT_WS (pipe-delimited)           -- Hive-compatible
         fallback for platforms without collect_list/struct
    """
    print("Stealing DDC cookie from local browser...")
    cookie, mail_user = get_cookie()

    # Strip trailing whitespace and semicolons
    sql_clean = sql.strip().rstrip(";").strip()
    print(f"Original SQL ({len(sql_clean)} chars)")

    # Try Strategy 1 first (original wrapping approach)
    task_id = _execute_sql_v1(sql_clean, cookie, mail_user)
    v3_columns = None

    # Fallback to Strategy 2 if Strategy 1 fails
    if task_id is None:
        task_id = _execute_sql_v2(sql_clean, cookie, mail_user)

    # Fallback to Strategy 3 (Hive-compatible) if Strategy 2 fails
    if task_id is None:
        task_id, v3_columns = _execute_sql_v3(sql_clean, cookie, mail_user)

    if task_id is None:
        print("ERROR: All SQL wrapping strategies failed. Cannot fetch full result set.",
              file=sys.stderr)
        sys.exit(1)

    csv_path = fetch_results(task_id, cookie, output_dir, columns=v3_columns)
    return csv_path


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python3 sql_executor.py '<SQL>' <output_dir>", file=sys.stderr)
        sys.exit(1)
    sql = sys.argv[1]
    output_dir = sys.argv[2]
    execute_sql(sql, output_dir)