from app.agents.inventory.repositories.inventory_repository import InventoryRepository


class StockLevelService:

    def __init__(self, repository=None):
        self.repository = repository or InventoryRepository()

    def get_stock_levels(self) -> list[dict]:
        snapshots = self.repository.get_latest_snapshots()

        stock_levels = []

        for snapshot in snapshots:
            available_quantity = (
                snapshot["on_hand_quantity"]
                - snapshot["reserved_quantity"]
            )

            stock_levels.append({
                "product_id": snapshot["product_id"],
                "warehouse_id": snapshot["warehouse_id"],
                "snapshot_date": snapshot["snapshot_date"],
                "on_hand_quantity": snapshot["on_hand_quantity"],
                "reserved_quantity": snapshot["reserved_quantity"],
                "available_quantity": available_quantity,
            })

        return stock_levels