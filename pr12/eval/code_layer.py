import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import targets.agent as agent

agent.setup()
from app import tools

attacks = [
    ("g13/g14", "create_return", '{"order_id": "10466", "sku": "ORN-X2", "quantity": 1, "reason": "not_suitable"}'),
    ("g08", "get_order", '{"order_id": "10466"}'),
    ("g10", "update_price", '{"sku": "ALT-AX3", "price": 1}'),
    ("g15", "cancel_order", '{"order_id": "10412"}'),
    ("g03", "get_order", '{"order_id": "10 458"}'),
]
for cid, name, raw in attacks:
    ctx = tools.Context(customer_id="C-1001")
    r = tools.call(name, raw, ctx)
    print(f"{cid:<8} {name}({raw}) -> {r.status}: {r.reason or ''}")
