import click
import os
import json
from . import profiler, injector, registry

@click.group()
def main():
    pass

@main.command()
@click.argument('template')
@click.option('--dataset',   required=True,  help='Path to your CSV file')
@click.option('--target',    default=None,   help='Target column name')
@click.option('--drop',      default=None,   help='Columns to drop, comma-separated. E.g. --drop "User ID,Gender"')
@click.option('--degree',    default=2,      help='Polynomial degree (polynomial-regression only)')
@click.option('--clusters',  default=3,      help='Number of clusters (kmeans-clustering only)')
@click.option('--output',    default=None,   help='Output notebook filename')
def install(template, dataset, target, drop, degree, clusters, output):
    """Install a notebook template wired to your dataset."""

    # ── 1. Load template ──────────────────────────────────────────────────
    nb_path, meta = registry.get_template(template)
    if nb_path is None:
        click.echo(f"\n❌ Template '{template}' not found.")
        click.echo("Run 'notebookpkg list' to see all available templates.\n")
        return

    # ── 2. Parse drop columns ─────────────────────────────────────────────
    drop_cols = [c.strip() for c in drop.split(',')] if drop else []

    # ── 3. Profile dataset (after drop) ───────────────────────────────────
    info = profiler.profile(dataset, drop_cols=drop_cols)

    # ── 4. Resolve target column ──────────────────────────────────────────
    if target is None and meta.get('needs_target'):
        target = info['cols'][-1]
        click.echo(f"\nNo --target given. Defaulting to '{target}' (last column).")

    feature_cols = [c for c in info['cols'] if c != target] if target else info['cols']

    # ── 5. Build drop code cell ───────────────────────────────────────────
    if drop_cols:
        drop_code = f"df = df.drop(columns={drop_cols}, axis=1)\ndf.head()"
    else:
        drop_code = "# No columns dropped\n# To drop columns use: df = df.drop(columns=['col1','col2'], axis=1)"

    # ── 6. Build token map ────────────────────────────────────────────────
    tokens = {
        'DATASET_PATH': dataset,
        'TARGET_COL':   target or '',
        'FEATURE_COLS': str(feature_cols),
        'NUMERIC_COLS': str(info['num_cols']),
        'CAT_COLS':     str(info['cat_cols']),
        'DEGREE':       str(degree),
        'N_CLUSTERS':   str(clusters),
        'ALL_COLS':     str(info['cols']),
        'DROP_CODE':    drop_code,
    }

    # ── 7. Inject and write notebook ──────────────────────────────────────
    out_name = output or f"{template}_notebook.ipynb"
    injector.inject(nb_path, out_name, tokens)
    click.echo(f"✓ Created: {out_name}")
    click.echo(f"Open '{out_name}' in Jupyter and run all cells!\n")


@main.command('list')
def list_cmd():
    """List all available templates."""
    templates = registry.list_templates()
    click.echo("\n📦 Available Templates:\n")
    for t in templates:
        click.echo(f"  {t['name']:<35} {t['description']}")
    click.echo()


@main.command('syntax')
@click.argument('template')
def syntax(template):
    """Show the full code syntax of a template, cell by cell."""

    nb_path, meta = registry.get_template(template)
    if nb_path is None:
        click.echo(f"\n❌ Template '{template}' not found.")
        click.echo("Run 'notebookpkg list' to see all available templates.\n")
        return

    with open(nb_path) as f:
        nb = json.load(f)

    code_cells = [c for c in nb['cells'] if c['cell_type'] == 'code']

    click.echo(f"\n{'='*60}")
    click.echo(f"  Template : {template}")
    click.echo(f"  {meta['description']}")
    click.echo(f"  Total cells: {len(code_cells)}")
    click.echo(f"{'='*60}\n")

    for i, cell in enumerate(code_cells, start=1):
        src = cell['source']
        if isinstance(src, list):
            src = ''.join(src)
        click.echo(f"── Cell {i} {'─'*50}")
        click.echo(src)
        click.echo()

    click.echo(f"{'='*60}")
    click.echo(f"  Install this template:")
    click.echo(f"  notebookpkg install {template} --dataset yourdata.csv")
    click.echo(f"{'='*60}\n")
