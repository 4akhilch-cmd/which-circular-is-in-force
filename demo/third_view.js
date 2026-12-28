// Browse every answer from the third test. Data comes from scripts/export_third_demo.py.
(function () {
  const rows = window.THIRD_TEST || [];
  const box = document.getElementById("third-browser");
  if (!rows.length || !box) return;
  const show = document.getElementById("third-show");
  const pick = document.getElementById("third-pick");
  const body = document.getElementById("third-answers");
  const link = document.getElementById("third-page");
  const img = document.getElementById("third-img");
  const wanted = {
    all: () => true,
    fixed: (r) => r.ours.right && !r.plain.right,
    wrong: (r) => !r.ours.right,
  };

  function addRow(name, side) {
    const tr = document.createElement("tr");
    if (side.highlight) tr.className = "highlight";
    [name, side.answer, side.right ? "Right" : "Wrong", side.cite || "none"].forEach((text) => {
      const td = document.createElement("td");
      td.textContent = text;
      tr.appendChild(td);
    });
    body.appendChild(tr);
  }

  function render() {
    const row = rows[Number(pick.value)];
    if (!row) return;
    document.getElementById("third-question").textContent = row.question + " Expected: " + row.expected + ".";
    body.textContent = "";
    addRow("In-force filter", { ...row.ours, highlight: true });
    addRow("Plain search", row.plain);
    const page = row.ours.page || row.plain.page;
    link.hidden = !page;
    if (page) {
      link.href = "assets/third/" + page + ".webp";
      img.src = link.href;
      img.alt = "Scanned page cited with " + (row.ours.page ? "the in-force filter: " + row.ours.cite : "plain search: " + row.plain.cite);
    }
  }

  function fill() {
    pick.textContent = "";
    rows.forEach((row, i) => {
      if (!wanted[show.value](row)) return;
      const option = document.createElement("option");
      option.value = String(i);
      option.textContent = row.question;
      pick.appendChild(option);
    });
    render();
  }

  show.addEventListener("change", fill);
  pick.addEventListener("change", render);
  box.hidden = false;
  fill();
})();
