.. Copyright (C) 2023-2024 Enzo Busseti

.. This file is part of Cvxportfolio.

.. Cvxportfolio is free software: you can redistribute it and/or modify it under
.. the terms of the GNU General Public License as published by the Free Software
.. Foundation, either version 3 of the License, or (at your option) any later
.. version.

.. Cvxportfolio is distributed in the hope that it will be useful, but WITHOUT
.. ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
.. FOR A PARTICULAR PURPOSE. See the GNU General Public License for more
.. details.

.. You should have received a copy of the GNU General Public License along with
.. Cvxportfolio. If not, see <https://www.gnu.org/licenses/>.

Data Interfaces 
===============

.. automodule:: cvxportfolio.data

.. py:module:: cvxportfolio
     :no-index:

Single-symbol data download and storage
---------------------------------------

.. autoclass:: YahooFinance

.. autoclass:: Fred

Market data servers
-------------------

.. autoclass:: UserProvidedMarketData

    .. automethod:: serve
    
    .. automethod:: trading_calendar

.. autoclass:: DownloadedMarketData

    .. automethod:: serve
    
    .. automethod:: trading_calendar

Aligning returns from your own prices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For :class:`UserProvidedMarketData`, row ``t`` describes the return earned from
the open at ``t`` to the next open, not the return that ended at ``t``.
Pandas labels ``pct_change()`` by the ending date, so shift those changes up one
row or divide the next open by the current open directly. Use adjusted open
prices if you want the returns to include corporate actions.

.. code-block:: python

   import pandas as pd
   from cvxportfolio import UserProvidedMarketData

   dates = pd.date_range("2024-01-02", periods=3, tz="UTC")
   opens = pd.DataFrame({"ASSET": [100.0, 110.0, 99.0]}, index=dates)
   returns = opens.shift(-1).div(opens).sub(1)
   # ASSET returns: +10% on Jan 2, -10% on Jan 3, NaN on Jan 4.
   market_data = UserProvidedMarketData(
       returns=returns, cash_key="cash", min_history=pd.Timedelta(0)
   )

The final asset return is missing because there is no next opening price.
Do not replace it with the previous day's return.

Base classes (for using other data sources)
-------------------------------------------

.. py:module:: cvxportfolio.data
     :no-index:

.. autoclass:: SymbolData

.. autoclass:: MarketData
    
    .. automethod:: serve

    .. automethod:: universe_at_time
    
    .. automethod:: trading_calendar
    
    .. autoproperty:: periods_per_year
    
    .. autoproperty:: full_universe
    
    .. automethod:: partial_universe_signature