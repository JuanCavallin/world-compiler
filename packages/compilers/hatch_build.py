"""Include the shared catalog for both direct wheels and source distributions."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CatalogHook(BuildHookInterface):
    def initialize(self, version, build_data):
        root = Path(self.root)
        dest = "sdsl_compilers/assets.yaml"
        # A build from an sdist already has the catalog in the package.
        if (root / "src" / dest).is_file():
            return
        source = root.parents[1] / "registry" / "assets.yaml"
        if self.target_name == "sdist":
            dest = "src/" + dest
        build_data["force_include"][str(source)] = dest
