#!/usr/bin/env python
#
# Author: Mike McKerns (mmckerns @caltech and @uqfoundation)
# Copyright (c) 2026 The Uncertainty Quantification Foundation.
# License: 3-clause BSD.  The full license text is available at:
#  - https://github.com/uqfoundation/mystic/blob/master/LICENSE
"""
test hypercube support history reading with ensemble (iter, id) logs
"""

import os
import tempfile

from mystic.monitors import LoggingMonitor, Monitor
from mystic.munge import write_support_file
from mystic.support import _read_hypercube_history


def test_ensemble_history_selection():
    with tempfile.TemporaryDirectory() as td:
        logf = os.path.join(td, 'ensemble.txt')
        m0 = LoggingMonitor(filename=logf)
        m1 = LoggingMonitor(filename=logf)
        m0([0.1, 0.2, 0.3], 1.0, id=0)
        m1([0.4, 0.5, 0.6], 2.0, id=1)
        m0([0.15, 0.25, 0.35], 0.5, id=0)
        m1([0.45, 0.55, 0.65], 1.5, id=1)
        m0([0.2, 0.3, 0.4], 0.1, id=0)

        # All ids grouped by iteration
        params, _ = _read_hypercube_history(logf)
        assert params == [
            [(0.1, 0.4), (0.15, 0.45), (0.2,)],
            [(0.2, 0.5), (0.25, 0.55), (0.3,)],
            [(0.3, 0.6), (0.35, 0.65), (0.4,)],
        ]

        # Select solver id=0
        params0, cost0 = _read_hypercube_history(logf, id=0)
        assert params0 == [
            [(0.1,), (0.15,), (0.2,)],
            [(0.2,), (0.25,), (0.3,)],
            [(0.3,), (0.35,), (0.4,)],
        ]
        assert cost0 == [1.0, 0.5, 0.1]

        # Select solver id=1
        params1, cost1 = _read_hypercube_history(logf, id=1)
        assert params1 == [
            [(0.4,), (0.45,)],
            [(0.5,), (0.55,)],
            [(0.6,), (0.65,)],
        ]
        assert cost1 == [2.0, 1.5]

        # Negative solver id selects last unique id
        params_last, cost_last = _read_hypercube_history(logf, id=-1)
        assert params_last == params1
        assert cost_last == cost1

        # Missing solver id raises IndexError
        try:
            _read_hypercube_history(logf, id=99)
        except IndexError:
            pass
        else:
            raise AssertionError("expected IndexError for unknown id")


def test_single_population_history():
    with tempfile.TemporaryDirectory() as td:
        sup = os.path.join(td, 'pop.py')
        m = Monitor()
        m([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], [1.0, 2.0])
        m([[0.15, 0.25, 0.35], [0.45, 0.55, 0.65]], [0.5, 1.5])
        write_support_file(m, sup)

        params_all, _ = _read_hypercube_history(sup)
        assert params_all == [
            [(0.1, 0.4), (0.15, 0.45)],
            [(0.2, 0.5), (0.25, 0.55)],
            [(0.3, 0.6), (0.35, 0.65)],
        ]

        params_member1, _ = _read_hypercube_history(sup, id=1)
        assert params_member1 == [
            [(0.4,), (0.45,)],
            [(0.5,), (0.55,)],
            [(0.6,), (0.65,)],
        ]


def test_hypercube_plotters_with_ensemble_logs():
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return

    from mystic.support import hypercube, hypercube_measures, hypercube_scenario

    with tempfile.TemporaryDirectory() as td:
        # 3-param ensemble log for hypercube
        log3 = os.path.join(td, 'ens3.txt')
        m0 = LoggingMonitor(filename=log3)
        m1 = LoggingMonitor(filename=log3)
        m0([0.1, 0.2, 0.3], 1.0, id=0)
        m1([0.4, 0.5, 0.6], 2.0, id=1)
        m0([0.15, 0.25, 0.35], 0.5, id=0)
        m1([0.45, 0.55, 0.65], 1.5, id=1)

        for nid in (None, 0, 1):
            fig = hypercube(log3, nid=nid, out=True)
            assert fig is not None
            plt.close(fig)

        # 6-param ensemble log for hypercube_measures (weights at 0,2,4; coords at 1,3,5)
        log6 = os.path.join(td, 'ens6.txt')
        w0 = LoggingMonitor(filename=log6)
        w1 = LoggingMonitor(filename=log6)
        w0([0.5, 0.1, 0.5, 0.2, 0.5, 0.3], 1.0, id=0)
        w1([0.6, 0.4, 0.6, 0.5, 0.6, 0.6], 2.0, id=1)
        w0([0.7, 0.15, 0.7, 0.25, 0.7, 0.35], 0.5, id=0)
        w1([0.8, 0.45, 0.8, 0.55, 0.8, 0.65], 1.5, id=1)

        for nid in (None, 0, 1):
            fig = hypercube_measures(log6, nid=nid, out=True)
            assert fig is not None
            plt.close(fig)

        # 4-param ensemble log for hypercube_scenario (1pt per axis + value)
        log4 = os.path.join(td, 'ens4.txt')
        s0 = LoggingMonitor(filename=log4)
        s1 = LoggingMonitor(filename=log4)
        s0([0.1, 0.2, 0.3, 0.5], 1.0, id=0)
        s1([0.4, 0.5, 0.6, 0.8], 2.0, id=1)
        s0([0.15, 0.25, 0.35, 0.6], 0.5, id=0)
        s1([0.45, 0.55, 0.65, 0.9], 1.5, id=1)

        for nid in (None, 0, 1):
            fig = hypercube_scenario(log4, nid=nid, out=True)
            assert fig is not None
            plt.close(fig)


if __name__ == '__main__':
    test_ensemble_history_selection()
    test_single_population_history()
    test_hypercube_plotters_with_ensemble_logs()
