import tempfile
from pathlib import Path

import numpy as np

from resoterre.plots import violin_plots


def test_violin_plot_large_dataset():
    with tempfile.TemporaryDirectory() as tmp_dir:
        data_1 = np.random.rand(1000)
        data_1[500] = 2.0
        data_2 = np.random.rand(1000)
        fig = violin_plots.violin_plot(
            plot_data=[
                {"data": data_1, "side": "low", "color": "red", "label": "Target"},
                {"data": data_2, "side": "high", "color": "dodgerblue", "label": "Output"},
            ],
            title="test",
            ylabel="units",
            sampling_threshold=10,
        )
        fig.savefig(Path(tmp_dir, "violin_plot.png"))
        assert Path(tmp_dir, "violin_plot.png").is_file()
