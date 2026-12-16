async function preview() {
  const response = await fetch('./Generative_Zoom.ipynb');
  if (!response.ok) return;
  const notebook = await response.json();
  for (const cell of notebook.cells) {
    if (cell.cell_type !== 'code') continue;
    const details = document.createElement('details');
    const title = document.createElement('summary');
    const code = document.createElement('pre');
    const source = cell.source.join('');
    title.textContent = source.match(/^#@title (.+)/)?.[1] || 'Check warm-up status';
    code.textContent = source.replace(/^#@title .+\n/, '');
    details.append(title, code);
    document.querySelector('#cells').append(details);
  }
}
preview().catch(() => {
  document.querySelector('#cells').textContent = 'Open in Colab to view the notebook cells.';
});
