from fastapi.testclient import TestClient

from crdefects.serve import create_app

CART = "def add_item(cart, item):\n    cart.append(item)\n    return cart\n"
BILLING = "def charge_card(card, amount):\n    return card.debit(amount)\n"

DIFF = """--- a/src/cart.py
+++ b/src/cart.py
@@ -1,3 +1,4 @@
 def add_item(cart, item):
-    cart.append(item)
+    if item not in cart:
+        cart.append(item)
     return cart
"""


def _client(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "cart.py").write_text(CART, encoding="utf-8")
    (repo / "src" / "billing.py").write_text(BILLING, encoding="utf-8")
    return TestClient(create_app(index_root=str(repo)))


def test_health_endpoint_reports_indexed_chunks(tmp_path):
    payload = _client(tmp_path).get("/healthz").json()
    assert payload["status"] == "ok"
    assert payload["indexed_chunks"] == 2


def test_review_endpoint_localises_diff_to_matching_function(tmp_path):
    client = _client(tmp_path)
    response = client.post("/review", json={"repo": "demo", "diff": DIFF, "top_k": 2})
    assert response.status_code == 200
    proposals = response.json()
    assert proposals, "expected at least one proposal for a matching diff"
    best = proposals[0]
    assert best["path"] == "src/cart.py"
    assert best["function"] == "add_item"
    assert 1 <= best["line"] <= 4


def test_review_endpoint_rejects_empty_diff_and_unindexed_app(tmp_path):
    client = _client(tmp_path)
    assert client.post("/review", json={"repo": "demo", "diff": "  "}).status_code == 422
    cold = TestClient(create_app(index_root=None))
    assert cold.post("/review", json={"repo": "demo", "diff": DIFF}).status_code == 503
