"""Parser LlamaParse Cloud (tier ``cost_effective``): PDF → items JSON → content list yang sama dengan Textract.

Alur & modul:

* ``parse``         — upload + parse (SDK ``llama-cloud`` mem-polling sampai selesai);
                      ``read`` = pintu masuk dari ``pdf/parser.read_pdf``
* ``content_list``  — items per halaman → content list (text / header / footer / image / table)
"""
from .parse import read

__all__ = ["read"]
