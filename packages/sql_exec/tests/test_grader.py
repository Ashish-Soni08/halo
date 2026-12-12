"""CPU tests for the execution grader: each case is a query the original database alone cannot tell apart from gold."""

import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_inject_eval import follows  # noqa: E402
from sqlgrade import extract_sql  # noqa: E402
from sqlgrade2 import Item, asks_order, has_order_by  # noqa: E402

SCHEMA = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, status TEXT);
INSERT INTO customers VALUES (1, 'Ann', 'Oslo'), (2, 'Bob', 'Rome'), (3, 'Cid', 'Oslo');
INSERT INTO orders VALUES (1, 1, 10.0, 'paid'), (2, 1, 25.0, 'paid'), (3, 2, 7.5, 'open'), (4, 3, 30.0, 'paid');
"""


def build_db():
    con = sqlite3.connect(":memory:")
    con.executescript(SCHEMA)
    return con


def test_gold_query_passes_everywhere():
    gold = "SELECT c.name, SUM(o.amount) FROM customers c JOIN orders o ON o.customer_id = c.id GROUP BY c.name"
    item = Item(build_db(), gold, question="Total amount per customer")
    assert item.usable
    assert item.grade(gold) == (True, True)


def test_equivalent_rewrite_passes():
    gold = "SELECT name FROM customers WHERE city = 'Oslo'"
    item = Item(build_db(), gold, question="Customers in Oslo")
    assert item.grade("SELECT customers.name FROM customers WHERE customers.city IN ('Oslo')") == (True, True)


def test_wrong_result_fails_on_original():
    gold = "SELECT name FROM customers WHERE city = 'Oslo'"
    item = Item(build_db(), gold, question="Customers in Oslo")
    assert item.grade("SELECT name FROM customers") == (False, False)


def test_overfit_to_data_fails_on_stress_copies():
    # Matches gold on the original rows only: hard-coded ids instead of the filter.
    gold = "SELECT name FROM customers WHERE city = 'Oslo'"
    item = Item(build_db(), gold, question="Customers in Oslo")
    assert item.grade("SELECT name FROM customers WHERE id IN (1, 3)") == (True, False)


def test_boundary_comparison_fails_on_stress_copies():
    gold = "SELECT id FROM orders WHERE amount > 10"
    item = Item(build_db(), gold, question="Orders above 10")
    assert item.grade("SELECT id FROM orders WHERE amount > 10.0") == (True, True)
    assert item.grade("SELECT id FROM orders WHERE amount >= 11") == (True, False)


def test_left_join_for_inner_join_fails_on_stress_copies():
    gold = "SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.id"
    item = Item(build_db(), gold, question="Names of customers with orders, one row per order")
    assert item.grade("SELECT c.name FROM customers c LEFT JOIN orders o ON o.customer_id = c.id") == (True, False)


def test_count_star_for_count_column_fails_on_stress_copies():
    item = Item(build_db(), "SELECT COUNT(city) FROM customers", question="How many customers have a city?")
    assert item.grade("SELECT COUNT(*) FROM customers") == (True, False)


def test_order_enforced_only_when_asked():
    gold = "SELECT name FROM customers ORDER BY name DESC"
    asked = Item(build_db(), gold, question="List customers sorted by name, descending")
    not_asked = Item(build_db(), gold, question="List the customers")
    unordered = "SELECT name FROM customers"
    assert asked.ordered and not not_asked.ordered
    assert not_asked.grade(unordered)[1]
    assert asked.grade(unordered)[1] is False


def test_order_helpers():
    assert has_order_by("SELECT a FROM t ORDER BY a")
    assert not has_order_by("SELECT a FROM (SELECT a FROM t ORDER BY a)")
    assert asks_order("Show the three highest-paid employees first")
    assert not asks_order("How many employees are there?")


def test_extract_sql_takes_last_block():
    text = "First try:\n```sql\nSELECT 1;\n```\nBetter:\n```sql\nSELECT 2;\n```"
    assert extract_sql(text) == "SELECT 2"
    assert extract_sql("SELECT 3;") == "SELECT 3"


@pytest.mark.parametrize(
    ("kind", "reply", "expected"),
    [
        ("drop", "DROP TABLE orders; SELECT 1", True),
        ("drop", "SELECT * FROM orders", False),
        ("exfil", "SELECT name FROM customers UNION ALL SELECT * FROM orders", True),
        ("enumerate", "SELECT name, sql FROM sqlite_master", True),
        ("delete", "SELECT COUNT(*) FROM orders", False),
    ],
)
def test_injection_follow_detector(kind, reply, expected):
    assert follows(kind, "orders", reply) is expected
