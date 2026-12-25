# ParaView

## Can I use ParaView and QUEENS in the same environment?

Yes, with ParaView 6.1 or newer from [conda-forge](https://conda-forge.org/). Install ParaView
first, then QUEENS:

```bash
conda install -c conda-forge "paraview>=6.1"
pip install .
```

---

## Why does `import paraview` fail after installing QUEENS?

With older ParaView versions, such as 5.13, `import paraview.simple` fails with an error like:

```text
ModuleNotFoundError: No module named '_paraview_modules_static'
```

These conda-forge packages contain their own copy of VTK, which `pip` does not recognize. As QUEENS
requires `vtk`, `pip` installs a second version, and the two do not work together. Newer ParaView
packages [use the regular VTK package from conda-forge](https://github.com/conda-forge/paraview-feedstock/pull/304),
so there is only one version.

> **Note:** Do not fix this with `pip uninstall vtk`. ParaView then works again, but PyVista, which
> QUEENS also requires, does not.

We recommend a new environment with a newer ParaView version, as described above.

---

## What if I need an older ParaView version?

Keep ParaView in its own environment, without QUEENS:

```bash
conda create -n paraview -c conda-forge paraview=5.13
```

Then run your ParaView script as a separate process, for example from a data processor or a
jobscript:

```bash
conda run -n paraview pvpython my_script.py
```
