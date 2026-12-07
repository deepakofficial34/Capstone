"""Execute notebook code cells in-process when a local Jupyter kernel is unavailable.

The notebook remains a regular runnable Jupyter notebook; this helper only
captures its completed outputs without opening a local kernel socket.
"""
from __future__ import annotations
import base64
import contextlib
import io
import sys
import traceback
from pathlib import Path

import nbformat as nbf


def execute(path: Path):
    nb = nbf.read(path, as_version=4)
    namespace = {"__name__": "__main__", "__file__": str(path)}
    captured = []

    def display(value, *args, **kwargs):
        try:
            from IPython.core.display import Image as IPyImage
            if isinstance(value, IPyImage):
                raw = value.data
                if isinstance(raw, str):
                    raw = raw.encode()
                captured.append(nbf.v4.new_output("display_data", data={
                    "image/png": base64.b64encode(raw).decode("ascii"),
                    "text/plain": "<Image>",
                }, metadata={}))
                return
        except Exception:
            pass
        if hasattr(value, "_repr_html_"):
            html = value._repr_html_()
            captured.append(nbf.v4.new_output("display_data", data={
                "text/html": html, "text/plain": repr(value)
            }, metadata={}))
        elif hasattr(value, "to_string"):
            captured.append(nbf.v4.new_output("display_data", data={
                "text/plain": value.to_string()
            }, metadata={}))
        else:
            captured.append(nbf.v4.new_output("display_data", data={
                "text/plain": repr(value)
            }, metadata={}))

    for count, cell in enumerate(nb.cells, start=1):
        if cell.cell_type != "code":
            continue
        cell.execution_count = count
        cell.outputs = []
        captured.clear()
        stdout = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout):
                exec(compile(cell.source, f"<notebook-cell-{count}>", "exec"), namespace)
            namespace["display"] = display
        except Exception:
            cell.outputs.append(nbf.v4.new_output("stream", name="stderr", text=traceback.format_exc()))
            nbf.write(nb, path)
            raise
        output_text = stdout.getvalue()
        if output_text:
            cell.outputs.append(nbf.v4.new_output("stream", name="stdout", text=output_text))
        cell.outputs.extend(captured)
        plt = namespace.get("plt")
        if plt:
            for fig_num in plt.get_fignums():
                fig = plt.figure(fig_num)
                buffer = io.BytesIO()
                fig.savefig(buffer, format="png", dpi=130, bbox_inches="tight")
                cell.outputs.append(nbf.v4.new_output("display_data", data={
                    "image/png": base64.b64encode(buffer.getvalue()).decode("ascii"),
                    "text/plain": "<Figure>",
                }, metadata={}))
                plt.close(fig)
        print(f"Executed notebook cell {count}", flush=True)
    nb.metadata["execution"] = {"engine": "in-process Python 3", "note": "Outputs captured by execute_notebook_offline.py."}
    nbf.write(nb, path)
    print(f"Saved executed notebook: {path}")


if __name__ == "__main__":
    execute(Path(sys.argv[1]).resolve())
