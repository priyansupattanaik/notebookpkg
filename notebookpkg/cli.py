import click
import os
from . import profiler, injector, registry

@click.group()
def main():
    pass

@main.command()
@click.argument('template')
@click.option('--dataset', required=True, help='Path to your CSV file')
@click.option('--target', default=None, help='Target column name (for regression templates)')
@click.option('--degree', default=2, help='Polynomial degree (for polynomial-regression)')
@click.option('--output', default=None, help='Output notebook filename')
def install(template, dataset, target, degree, output):
    """Install a notebook template wired to your dataset."""
    nb_path, meta = registry.get_template(template)
    if nb_path is None:
        click.echo(f"\n❌ Template '{template}' not found.")
        click.echo("Run 'notebookpkg list' to see all available templates.\n")
        return

    info = profiler.profile(dataset)

    if target is None and meta.get('needs_target'):
        target = info['cols'][-1]
        click.echo(f"\nNo --target given. Defaulting to '{target}' (last column).")

    feature_cols = [c for c in info['cols'] if c != target] if target else info['cols']

    tokens = {
        'DATASET_PATH': dataset,
        'TARGET_COL':   target or '',
        'FEATURE_COLS': str(feature_cols),
        'NUMERIC_COLS': str(info['num_cols']),
        'CAT_COLS':     str(info['cat_cols']),
        'DEGREE':       str(degree),
        'ALL_COLS':     str(info['cols']),
    }

    out_name = output or f"{template}-output.ipynb"
    injector.inject(nb_path, out_name, tokens)
    click.echo(f"Open '{out_name}' in Jupyter and run all cells!\n")

@main.command('list')
def list_cmd():
    """List all available templates."""
    templates = registry.list_templates()
    click.echo("\n📦 Available Templates:\n")
    for t in templates:
        click.echo(f"  {t['name']:<35} {t['description']}")
    click.echo()
