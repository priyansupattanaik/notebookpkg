import json

def inject(template_path, output_path, tokens):
    with open(template_path) as f:
        nb = json.load(f)

    for cell in nb['cells']:
        src = cell['source']
        if isinstance(src, list):
            src = ''.join(src)
        for k, v in tokens.items():
            src = src.replace('{{' + k + '}}', str(v))
        cell['source'] = src

    with open(output_path, 'w') as f:
        json.dump(nb, f, indent=1)

    print(f"✓ Created: {output_path}")
