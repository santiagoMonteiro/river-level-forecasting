import unittest

import numpy as np
import pandas as pd

from analyze_forecast_robustness import (bootstrap_indices, classify_training_climatology,
                                         seasonal_forecasts, seasonal_source_dates)


class RobustnessTests(unittest.TestCase):
    def test_calendar_year_and_leap_day(self):
        dates = pd.to_datetime(['2020-02-29', '2021-03-01', '2024-02-29'])
        self.assertEqual(seasonal_source_dates(dates).strftime('%Y-%m-%d').tolist(),
                         ['2019-02-28', '2020-03-01', '2023-02-28'])

    def test_seasonal_cannot_see_after_origin(self):
        dates = pd.date_range('2020-01-01', '2022-12-31')
        series = pd.Series(np.arange(len(dates)), index=dates)
        frame = pd.DataFrame({'model':['timesfm'], 'seed':[0], 'station':['x'],
                              'origin':pd.to_datetime(['2021-01-01']),
                              'target_date':pd.to_datetime(['2022-01-02']), 'y_pred':[0.]})
        with self.assertRaisesRegex(ValueError, 'after a forecast origin'):
            seasonal_forecasts(frame, {'x':series})

    def test_climatology_never_uses_test(self):
        dates = pd.date_range('1991-01-01', '2023-12-31')
        values = np.sin(2*np.pi*dates.dayofyear.to_numpy()/365)
        series = pd.Series(values, index=dates)
        changed = series.copy(); changed.loc['2021-01-01':] = 100000
        phase, low, high = classify_training_climatology(series)
        phase2, low2, high2 = classify_training_climatology(changed)
        np.testing.assert_array_equal(phase, phase2)
        self.assertEqual((low,high), (low2,high2))
        self.assertEqual(set(phase), {'low','high','rising','falling'})

    def test_bootstrap_blocks_wrap_and_repeatably_sample(self):
        indices = bootstrap_indices(10, 3, replicates=10, seed=19)
        np.testing.assert_array_equal(indices, bootstrap_indices(10,3,replicates=10,seed=19))
        self.assertEqual(indices.shape, (10,10))
        np.testing.assert_array_equal((indices[:,:2]+1)%10, indices[:,1:3])

if __name__ == '__main__':
    unittest.main()
