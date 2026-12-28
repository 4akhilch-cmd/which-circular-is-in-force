"""Document loaders for real-world circulars (e.g. RBI HTML notifications)."""

from inforce.loaders.rbi import (
    RBI_ATTRIBUTION,
    RbiNotification,
    extract_rbi_notification,
    load_rbi_folder,
    render_document_pages,
)

__all__ = [
    "RBI_ATTRIBUTION",
    "RbiNotification",
    "extract_rbi_notification",
    "load_rbi_folder",
    "render_document_pages",
]
