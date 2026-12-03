"""Install carrier-scoped task views and summaries for the shared worker pool."""

from farco import insertion_cache as lazy_insertion, ownership as ledger
from farco import master_columns as metadata_only, task_projection as projection


class Scoped:
    @staticmethod
    def install():
        ledger.install()
        lazy_insertion.install()
        metadata_only.install()
        projection.install()
        ledger.engine._initialize_worker = ledger.initialize_worker

    @staticmethod
    def uninstall():
        projection.uninstall()
        metadata_only.uninstall()
        lazy_insertion.uninstall()
        ledger.uninstall()
