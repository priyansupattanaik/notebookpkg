import os
import json

TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), 'templates')

def list_templates():
    templates = []
    for name in sorted(os.listdir(TEMPLATES_DIR)):
        meta_path = os.path.join(TEMPLATES_DIR, name, 'meta.json')
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            templates.append(meta)
    return templates

def get_template(name):
    t_dir = os.path.join(TEMPLATES_DIR, name)
    if not os.path.exists(t_dir):
        return None, None
    nb_path = os.path.join(t_dir, 'template.ipynb')
    meta_path = os.path.join(t_dir, 'meta.json')
    with open(meta_path) as f:
        meta = json.load(f)
    return nb_path, meta
