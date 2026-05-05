import json

def inject(template_path, output_path, tokens):
    """
    Read template notebook, replace all {{TOKEN}} placeholders,
    and write the result to output_path.
    """
    with open(template_path) as f:
        nb = json.load(f)

    for cell in nb['cells']:
        src = cell['source']
        if isinstance(src, list):
            src = ''.join(src)
        for key, value in tokens.items():
            src = src.replace('{{' + key + '}}', str(value))
        cell['source'] = src

    with open(output_path, 'w') as f:
        json.dump(nb, f, indent=1)
