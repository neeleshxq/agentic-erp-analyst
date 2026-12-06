"""Generate fake ERP data (vendors, purchase orders, invoices, inventory).

The data is deterministic (fixed seed) and contains *seeded problems* so the
agent has real anomalies to find:

* ~12% of invoices are billed at a different amount than their purchase order
* 6 purchase orders are invoiced twice (duplicate invoices)
* ~1/3 of inventory items are below their reorder level

Usage:
    python build_erp.py            # create the CSVs in data/ (overwrites)
"""
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ERP_FILES = ["vendors.csv", "purchase_orders.csv", "invoices.csv", "inventory.csv"]

VENDOR_NAMES = [
    "Apex Packaging", "BlueRiver Logistics", "Cedar Industrial Supply", "DeltaPrint Works",
    "EverGreen Plastics", "Falcon Electronics", "GreenLeaf Paper", "Horizon Steelworks",
    "Ironbridge Tools", "JadeStone Textiles", "Keystone Fasteners", "Lumen Lighting",
    "Meridian Chemicals", "NorthStar Components", "Orchid Labels", "Pinnacle Rubber",
    "Quartz Machinery", "Redwood Pallets", "Summit Adhesives", "Tidal Freight",
]

ITEM_NAMES = [
    "Corrugated Box L", "Corrugated Box M", "Pallet Wrap Roll", "Packing Tape", "Bubble Wrap",
    "Shipping Label Roll", "Steel Bolt M8", "Steel Nut M8", "Hex Key Set", "LED Panel 40W",
    "Power Cable 2m", "Circuit Board A1", "Rubber Gasket", "Industrial Adhesive 5L",
    "Cleaning Solvent 10L", "Wooden Pallet", "Cotton Fabric Roll", "Zip Ties 500pk",
    "Safety Gloves", "Safety Goggles", "Barcode Scanner", "Thermal Printer Paper",
    "Plastic Crate", "Foam Insert",
]


def build_erp_csvs(seed: int = 42, data_dir: Path = DATA_DIR) -> dict:
    rnd = random.Random(seed)
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    vendors = []
    for i, name in enumerate(VENDOR_NAMES, start=1):
        slug = "".join(ch for ch in name.lower() if ch.isalnum())
        vendors.append((f"V{i}", name, f"accounts@{slug}.example"))
    vendor_ids = [v[0] for v in vendors]

    pos, invs = [], []
    for i in range(1, 201):
        vendor_id = rnd.choice(vendor_ids)
        amount = round(rnd.uniform(200, 20000), 2)
        order_date = f"2026-{rnd.randint(1, 11):02d}-{rnd.randint(1, 28):02d}"
        pos.append((f"PO{i}", vendor_id, amount, order_date))

        # ~12% of invoices are billed at a different amount than the PO (seeded mismatch)
        if rnd.random() < 0.12:
            inv_amount = round(amount * rnd.choice([0.9, 1.1, 1.25]), 2)
        else:
            inv_amount = amount
        invs.append((f"INV{i}", f"PO{i}", vendor_id, inv_amount, "pending"))

    # 6 duplicate invoices: the same PO billed a second time
    for n, po in enumerate(rnd.sample(pos, 6), start=201):
        invs.append((f"INV{n}", po[0], po[1], po[2], "pending"))

    inventory = []
    for i, item in enumerate(ITEM_NAMES, start=1):
        reorder_level = rnd.randint(50, 250)
        stock = int(reorder_level * rnd.uniform(0.3, 2.5))
        inventory.append((f"I{i}", item, rnd.choice(vendor_ids), stock, reorder_level,
                          round(rnd.uniform(1, 80), 2)))

    frames = {
        "vendors.csv": pd.DataFrame(vendors, columns=["vendor_id", "name", "email"]),
        "purchase_orders.csv": pd.DataFrame(pos, columns=["po_id", "vendor_id", "amount", "order_date"]),
        "invoices.csv": pd.DataFrame(invs, columns=["invoice_id", "po_id", "vendor_id", "amount", "status"]),
        "inventory.csv": pd.DataFrame(
            inventory, columns=["item_id", "item_name", "vendor_id", "stock", "reorder_level", "unit_cost"]
        ),
    }
    for filename, df in frames.items():
        df.to_csv(data_dir / filename, index=False)
    return {name: len(df) for name, df in frames.items()}


def ensure_erp_csvs(data_dir: Path = DATA_DIR) -> bool:
    """Create the ERP CSVs only if any of them is missing. Returns True if created."""
    data_dir = Path(data_dir)
    if all((data_dir / f).exists() for f in ERP_FILES):
        return False
    build_erp_csvs(data_dir=data_dir)
    return True


if __name__ == "__main__":
    counts = build_erp_csvs()
    for name, rows in counts.items():
        print(f"wrote data/{name} ({rows} rows)")
    print("Now run: streamlit run app.py   (the app loads the CSVs into DuckDB automatically)")
