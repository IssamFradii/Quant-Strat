# datetime object as index and securities' ids as columns

import numpy as np
import pandas as pd
from pandas.tseries.offsets import MonthEnd, MonthBegin
import factor_h.quantlib as aql





class CoreFactor():

    def __init__(self, freq=None, backtest_start=None, backtest_end=None):
        self.freq = freq
        self.backtest_start = backtest_start
        self.backtest_end = backtest_end
        self.esg_quantile = None
        self.max_industry_weight = None
        self.price_data = None
        self.universe = None
        self.esg_metric = None
        self.market_cap = None
        self.industries = None
        self.market_index = None
        self.aggregate_vol = None
        self.duration = None
        self.asset_class = "Equity" or "Bonds"

    def statistics_table(self):
        def format_columns(df):
            df = df.T
            df = df.astype('float').round(2)
            for col in df.columns:
                if '(%)' in col:
                    df[col] = df[col].astype('str') + '%'
            return df.T

        ret = lisa.get_prices(tickers=[AEQUAM_TICKER, BENCHMARK]).pct_change().dropna()
        ret = ret.loc[: self.last_date_portfolio, :]
        stat_table = {
            'Annualized Return (%)': aeqlib.quantlib.annualized_return(ret, 'daily') * 100,
            'Annualized Volatility (%)': aeqlib.quantlib.volatility(ret, 'daily') * 100,
            'Semi Volatility (%)': aeqlib.quantlib.semi_volatility(ret, 'daily') * 100,
            'Sharpe Ratio': aeqlib.quantlib.sharpe(ret, 'daily'),
            'CVar 95%': aeqlib.quantlib.expected_shortfall(ret, level=0.95),
            'Max Draw-down (%)': aeqlib.quantlib.max_draw_down(ret) * 100,
            'Calmar': aeqlib.quantlib.calmar(ret),
            'Information Ratio': aeqlib.quantlib.information_ratio(ret, AEQUAM_TICKER, BENCHMARK),
            'Tracking Error': aeqlib.quantlib.tracking_error(ret, AEQUAM_TICKER, BENCHMARK),
            'Alpha': aeqlib.quantlib.alpha_ptf(ret, AEQUAM_TICKER, BENCHMARK),
            'Beta': aeqlib.quantlib.beta_ptf(ret, AEQUAM_TICKER, BENCHMARK),
        }
        df = pd.DataFrame(stat_table, index=[AEQUAM_TICKER, BENCHMARK]).T
        df.loc[['Information Ratio', 'Tracking Error', 'Alpha', 'Beta'], BENCHMARK] = None
        df = format_columns(df).reset_index()
        df.columns = ['Metric', 'AEE', 'Benchmark']

        return df




    def calc_perf_ptf(self):

        # make sure that we only use securities that are in price_data and self.weights
        common_columns = [x for x in self.price_data.columns if x in self.weights.columns]
        price_data = self.price_data.reindex(index=self.price_data.index, columns=common_columns)
        return_data = price_data.pct_change(limit=3)
        return_data = return_data[(return_data.index >= self.backtest_start) & (return_data.index <= self.backtest_end)]

        weights = self.weights.resample('D').ffill()
        weights = weights.reindex(index=return_data.index, columns=common_columns)

        weights = weights[(pd.isnull(return_data) == False)]

        weights = weights.transpose()
        weights /= weights.sum()
        weights = weights.transpose()

        self.ptf_return = (weights * return_data).sum(axis=1)

    def calc_perf_bench(self):
        pass

    def initialize_weights_credit(self, df:pd.DataFrame):
        if self.universe is None:
            print('Error: You need to pass a universe to get_universe() first')
            return
        if self.freq is None or self.backtest_start is None or self.backtest_end is None:
            print(
                'Error: You need to change attribute self.freq to ''Q'' or ''M'' and check backtest_end and backtest_start')
            return
        if self.duration is None:
            print('Error: You need to pass duration and spread data to get_duration() and get_spread() first')
            return

        weights = df.copy()
        weights['MV*D'] = weights['Market Value'] * weights['Duration']
        weights = weights.groupby(['Date', 'ISIN'])['MV*D'].sum().reset_index()
        weights['Weights'] = weights['MV*D'] / weights.groupby('Date')['MV*D'].transform('sum')
        weights = weights.pivot_table(index='Date', columns='ISIN', values='Weights', aggfunc='sum')
        weights = weights.resample("D").ffill()
        weights = weights[(weights.index >= self.backtest_start) & (weights.index <= self.backtest_end)]
        self.weights = weights.dropna(axis=0, how='all')


    def initialize_weights_equity(self):
        if self.universe is None:
            print('Error: You need to pass a universe to get_universe() first')
            return
        if self.freq is None or self.backtest_start is None or self.backtest_end is None:
            print(
                'Error: You need to change attribute self.freq to ''Q'' or ''M'' and check backtest_end and backtest_start')
            return
        if self.duration is None:
            print('Error: You need to pass duration and spread data to get_duration() and get_spread() first')
            return
        weights = self.universe.resample(self.freq).pad()

        weights = pd.DataFrame(data=weights.values, index=weights.index + MonthBegin(1), columns=weights.columns)
        weights = weights[(weights.index >= self.backtest_start) & (weights.index <= self.backtest_end)]
        self.weights = weights.dropna(axis=0, how='all')

    def eliminate_highest_vol(self, vol_quantile=None, vol_method=None, vol_horizon_days=None):
        if vol_quantile is None or vol_method is None or vol_horizon_days is None:
            print(f"Error: You need to pass arguments vol_quantile, vol_method, and vol_horizon_days")
            return
        if self.weights is None:
            print(f"Error: Please run create_weights() first")
            return
        if self.price_data is None:
            print('Error: You need to pass price data to get_prices() first')
            return
            # calculate vol
        vol_df = self.calculate_df_vol(self.price_data.pct_change(limit=3), vol_method, vol_horizon_days)
        vol_df = vol_df.resample(self.freq).ffill()
        vol_df = pd.DataFrame(data=vol_df.values, index=vol_df.index + MonthBegin(1), columns=vol_df.columns)

        # make sure that we only use securities that are in vol_df and self.weights
        common_columns = [x for x in vol_df.columns if x in self.weights.columns]
        vol_df = vol_df.reindex(index=self.weights.index, columns=common_columns)
        self.weights = self.weights.reindex(index=self.weights.index, columns=common_columns)
        mask_vol = (self.weights > 0)
        vol_df = vol_df[mask_vol]

        # apply vol filter
        self.weights = self.weights.transpose()
        vol_df = vol_df.transpose()
        self.weights = self.weights[vol_df < vol_df.quantile(vol_quantile)]
        self.weights = self.weights.transpose()

    @staticmethod
    def calculate_df_vol(return_data, vol_method, vol_horizon_days):
        if vol_method == 'std':
            return return_data.rolling(window=vol_horizon_days, min_periods=25).std()

    def apply_esg_filter(self, esg_quantile=None):
        if self.esg_metric is None:
            print(f"Error: you need to pass the esg data to get_esg_metric() first")
            return
        if self.weights is None:
            print(f"Error: Please run create_weights() first")
            return
        # change freq of esg data
        esg_data = self.esg_metric.resample(self.freq).ffill()
        esg_data = pd.DataFrame(data=esg_data.values, index=esg_data.index + MonthBegin(1), columns=esg_data.columns)

        # make sure that we only use securities that are in esg_data and self.weights
        common_columns = [x for x in esg_data.columns if x in self.weights.columns]
        esg_data = esg_data.reindex(index=self.weights.index, columns=common_columns)
        self.weights = self.weights.reindex(index=self.weights.index, columns=common_columns)
        mask_esg = (self.weights > 0)
        esg_data = esg_data[mask_esg]

        # apply esg filter
        self.weights = self.weights.transpose()
        esg_data = esg_data.transpose()
        self.weights = self.weights[esg_data >= esg_data.quantile(esg_quantile)]
        self.weights = self.weights.transpose()

    def industry_constraint(self, max_weight=None):
        pass

    def run_analytics(self):
        pass

    def rebase_weights(self):
        self.weights = self.weights.transpose()
        self.weights /= self.weights.sum()
        self.weights = self.weights.transpose()

# import pandas as pd
# import numpy as np
# from pandas.tseries.offsets import MonthEnd, MonthBegin, DateOffset
#
# class CoreFactor:
#     def __init__(self, freq=None, backtest_start=None, backtest_end=None):
#         self.freq = freq
#         self.backtest_start = backtest_start
#         self.backtest_end = backtest_end
#         self.price_data = None
#         self.weights = None
#         self.ptf_return = None
#         self.asset_class = "Bonds"
#
#     def calc_perf_ptf(self):
#         if self.price_data is None or self.weights is None:
#             print('Error: price_data and weights must be set before calculating performance.')
#             return
#
#         common_columns = self.price_data.columns.intersection(self.weights.columns)
#         price_data = self.price_data[common_columns]
#         weights = self.weights[common_columns]
#
#         return_data = price_data.pct_change()
#
#         weights = weights.shift(1)
#         weights = weights.reindex(return_data.index).fillna(method='ffill')
#         weights = weights.fillna(0)
#
#         # Calculate weighted returns
#         weighted_returns = weights * return_data
#
#         # Sum weighted returns to get portfolio return
#         self.ptf_return = weighted_returns.sum(axis=1)
#
#     def initialize_weights_credit(self, df: pd.DataFrame):
#
#         if self.freq is None or self.backtest_start is None or self.backtest_end is None:
#             print('Error: You need to set freq, backtest_start, and backtest_end.')
#             return
#         df['Date'] = pd.to_datetime(df['Date'])
#
#         df_filtered = df[(df['Date'] >= self.backtest_start) & (df['Date'] <= self.backtest_end)]
#         df_filtered['MV*D'] = df_filtered['Market Value'] * df_filtered['Duration']
#
#         weights = df_filtered.groupby(['Date', 'ISIN'])['MV*D'].sum().unstack()
#
#         total_MV_D_per_date = weights.sum(axis=1)
#
#         weights = weights.div(total_MV_D_per_date, axis=0)
#
#         weights = weights.fillna(0)
#         weights = weights.resample(self.freq).ffill()
#         weights.index = weights.index + MonthBegin(1)
#         weights = weights[(weights.index >= self.backtest_start) & (weights.index <= self.backtest_end)]
#         self.weights = weights
#
#     def get_price_data(self, df: pd.DataFrame):
#         df['Date'] = pd.to_datetime(df['Date'])
#         df_filtered = df[(df['Date'] >= self.backtest_start) & (df['Date'] <= self.backtest_end)]
#         if 'Mid Price' not in df_filtered.columns:
#             df_filtered['Mid Price'] = (df_filtered['Bid Price'] + df_filtered['Ask Price']) / 2
#         price_data = df_filtered.pivot_table(index='Date', columns='ISIN', values='Mid Price', aggfunc='last')
#         price_data = price_data.dropna(axis=1, how='all')
#         self.price_data = price_data
#
#     def rebase_weights(self):
#         self.weights = self.weights.div(self.weights.sum(axis=1), axis=0).fillna(0)

