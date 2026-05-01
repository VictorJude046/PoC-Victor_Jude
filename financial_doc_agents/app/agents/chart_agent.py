"""Chart agent for building visualizations from uploaded documents."""

from __future__ import annotations

from app.services.chart_service import ChartBuildResult, build_chart_from_files


class ChartAgent:
    """Generate chart payloads from reliable extracted structured data."""

    def generate(self, files: list[object], prompt: str) -> ChartBuildResult:
        """Build a chart result from the active chat's uploaded files."""

        return build_chart_from_files(files, prompt)

