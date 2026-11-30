import numpy as np

from flimkit_mufle.synth import syntheticSpectralTemporal
from flimkit_mufle.model import fitMufle


def _correlation(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def test_recovers_two_components():
    data, wl, res, irf, truth = syntheticSpectralTemporal(seed=1)
    out = fitMufle(data, wl, res, irf, n_components=2)
    assert out['success']

    order = np.argsort(truth['taus'])
    tru_taus = truth['taus'][order]
    tru_spectra = truth['spectra'][order]

    rel = np.abs(out['taus'] - tru_taus) / tru_taus
    assert np.all(rel < 0.15), (out['taus'], tru_taus, rel)

    for k in range(2):
        corr = _correlation(out['spectra'][k], tru_spectra[k])
        assert corr > 0.95, (k, corr)

    assert out['chi2_reduced'] < 2.0, out['chi2_reduced']


def test_single_component_recovers_tau():
    comp = ({'tau_ns': 2.0, 'peak_nm': 500.0, 'width_nm': 40.0, 'height': 1.0},)
    data, wl, res, irf, truth = syntheticSpectralTemporal(components=comp, seed=2)
    out = fitMufle(data, wl, res, irf, n_components=1)
    rel = abs(out['taus'][0] - truth['taus'][0]) / truth['taus'][0]
    assert rel < 0.1, (out['taus'][0], truth['taus'][0])


def test_array_accessor_passthrough():
    from flimkit_mufle.accessor import spectral_stack
    data, wl, res, irf, truth = syntheticSpectralTemporal(seed=3)
    out_wl, stack, tcspc = spectral_stack(data, wavelengths=wl)
    assert stack.shape == data.shape
    assert tcspc is None
    assert np.allclose(out_wl, wl)


def test_results_figure_follows_the_text_colour():
    import matplotlib
    from flimkit_mufle.results import theme_colours
    with matplotlib.rc_context({'text.color': 'white'}):
        assert theme_colours() == ('black', 'white')
    with matplotlib.rc_context({'text.color': 'black'}):
        assert theme_colours() == ('white', 'black')


class _OneBasedReader:
    n_channels = 2
    tcspc_res = 1e-11
    rows = {1: np.full(4, 1.0), 2: np.full(4, 9.0)}

    def summed_decay(self, channel=None):
        if channel is None or int(channel) < 1:
            return self.rows[2]
        return self.rows[int(channel)]


class _ActiveIdReader(_OneBasedReader):
    _active = [1, 2]

    def summed_decay(self, channel=None):
        pos = self._active.index(channel) if channel in self._active else int(channel)
        return list(self.rows.values())[pos]


def test_every_channel_is_read_once_on_one_based_readers():
    from flimkit_mufle.accessor import spectral_stack
    _, stack, _ = spectral_stack(_OneBasedReader())
    assert stack[:, 0].tolist() == [1.0, 9.0]


def test_every_channel_is_read_once_on_ptu_style_readers():
    from flimkit_mufle.accessor import spectral_stack
    _, stack, _ = spectral_stack(_ActiveIdReader())
    assert stack[:, 0].tolist() == [1.0, 9.0]
