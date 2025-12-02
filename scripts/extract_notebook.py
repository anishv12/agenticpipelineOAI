import json

with open('decompose-query-and-hyde (1).ipynb', 'r', encoding='utf-8') as f:
    notebook = json.load(f)

# Extract all code cells
code_cells = []
for cell in notebook.get('cells', []):
    if cell.get('cell_type') == 'code':
        source = ''.join(cell.get('source', []))
        code_cells.append(source)

# Write to a Python file
with open('evidence_retriever_extracted.py', 'w', encoding='utf-8') as f:
    f.write('# Extracted from decompose-query-and-hyde (1).ipynb\n\n')
    for i, code in enumerate(code_cells):
        f.write(f'# Cell {i+1}\n')
        f.write(code)
        f.write('\n\n')

print("Extraction complete!")
