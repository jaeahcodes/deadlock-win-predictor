import numpy as np 
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
# creating functions for visualizing
class deadlockVisualizer:
    def __init__(self, matchID = None):
    
    # start by initializing data so match_id is none
    # this prevents graphing as matches are associated with ID
        self.matchID = matchID
    
    def plotWinChance(matchID, prob, min, team, winner):
        """
        Plots the win chance of a team over time. 
        Uses the match_id, probability, minutes, team of a player,
        and true winner to show the outcome.
        Prob, min, and winner are to be found using the module for predicting probability of win chance.
        
        Args:
            matchID (int): ID of the match being plotted
            prob (array): Array of win probability, found after modeling.
            min (array): Array of minutes from match, found after modeling.
            team (int): Team that the player belongs to.
            winner (int): Team that won the game.
        
        Returns:
            Plotted win chance over the course of a game
        """
        
        outcome = "Won" if winner == team else "Lost"
        
        x = np.asarray(min, dtype=float)
        y = np.asarray(prob, dtype=float)

        fig = go.Figure()

        def add_shading(x0, x1, y0, y1):

            if y0 == 0.5 and y1 == 0.5:
                return

            color = (
                "rgba(14, 94, 152, 0.25)"
                if (y0 + y1) / 2 > 0.5
                else "rgba(214, 39, 40, 0.25)"
            )

            fig.add_trace(go.Scatter(
                x = [x0, x1, x1, x0],
                y = [0.5, 0.5, y1, y0],
                fill = "toself",
                fillcolor = color,
                line = dict(width = 0),
                mode = "lines",
                showlegend = False,
                hoverinfo = "skip"
            ))

        # create shaded regions between consecutive observations
        for i in range(len(x) - 1):

            x0, x1 = x[i], x[i + 1]
            y0, y1 = y[i], y[i + 1]

            # check if probability crosses 50%
            if (y0 - 0.5) * (y1 - 0.5) < 0:

                # interpolate crossing point
                cross_x = x0 + (
                    (0.5 - y0) * (x1 - x0) / (y1 - y0)
                )

                # shade first segment
                add_shading(x0, cross_x, y0, 0.5)

                # shade second segment
                add_shading(cross_x, x1, 0.5, y1)

            else:
                # no crossing
                add_shading(x0, x1, y0, y1)

        # probability line
        fig.add_trace(go.Scatter(
            x = x,
            y = y,
            mode = "lines+markers",
            line = dict(color = "#222222", width = 1.5),
            marker = dict(size = 6),
            name = f"{team} Win Probability",
            hovertemplate=(
                "Time: %{x:.0f} min"
                "<br> Win Probability: %{y:.2%}"
                "<extra></extra>"
            )
        ))

        # 50% reference line
        fig.add_hline(
            y = 0.5,
            line_dash = "dash",
            line_color = "gray",
            opacity = 0.7
        )

        fig.update_layout(
            title = f"Win Probability Curve — Match {matchID} (Actual Outcome: {outcome})",
            xaxis_title = "Match Time (Minutes)",
            yaxis_title = f"{team} Win Probability",
            yaxis = dict(
                range = [0, 1],
                tickformat=".0%"
            ),
            template = "plotly_white",
            height = 400,
            hovermode = "x unified",
            showlegend = False
        )

        return fig


    
    # plots individual stats
    def plotPlayerStats(min, stat, stat_name):
        """
        Creates a plot for a player with a given stat over time of a match.
        
        Min is the minute during the game the stat happened, stat is the requested stat.
        This allows for a player to use data from a given match and track data such as kills over time.
        
        Args:
            min (array): Array of minutes (or time frame) from match.
            stat (array): Array of a chosen statistic to be plotted on a graph.
            stat_name (string): Name of the stat being plotted.
        
        Returns:
            Plotted statistic over the course of a match, i.e. kills over time.
        """
        
        df = pd.DataFrame({
        "Minutes": min,
        stat_name: stat
        })

        fig = px.line(
            df,
            x = "Minutes",
            y = stat_name,
            markers = True,
            title = f"{stat_name} Over Match Duration"
        )

        fig.update_traces(
            line = dict(color = "#222222", width = 1.5),
            marker = dict(size=5),
            hovertemplate = (
                "Time: %{x:.0f} min"
                f"<br>{stat_name}: "+"%{y}<extra></extra>"
            )
        )

        fig.update_layout(
            xaxis_title = "Match Time (Minutes)",
            yaxis_title = stat_name,
            template = "plotly_white",
            height = 300,
            hovermode = "x unified"
        )

        fig.update_xaxes(showgrid = True, gridcolor = "rgba(128,128,128,0.2)")
        fig.update_yaxes(showgrid = True, gridcolor = "rgba(128,128,128,0.2)")

        return fig

    # plots networth on a stacked graph over the course of a game
    def plotNetworth(df, min = "minutes",
                    networth = "player_net_worth",
                    kills = "gold_players",
                    laning = "gold_laning",
                    neutral = "gold_neutral",
                    boss = "gold_bosses",
                    treasure = "gold_treasure",
                    denies = "gold_denied",
                    gold_lost = "gold_lost",
                    gold_breakable = "gold_breakable",
                    gold_bonus = "gold_bonus"):
        """
        Creates a plot of a players net worth over the course of a game.
        
        Uses a selected hero from a match as a dataframe, and selects all statistics that go into net worth for a stacked plot.
        
        Returns:
            Plotted net worth over the course of a match.
        """
        
        sources = [kills, laning, neutral, boss, treasure, denies, gold_breakable, gold_bonus]

        labels = ["Hero Kills & Assists", "Lane Creeps", "Neutrals (Jungle)", "Objectives", "Treasure", "Denies", "Breakables", "Team Bonus"]

        colors = [
            "#49a467", "#2e7360", "#2e7312",
            "#4c8f31", "#92d277", "#8DDCDC",
            "#9EEEB2", "#EEE582"
        ]

        fig = go.Figure()

        # stacked gold sources
        for source, label, color in zip(sources, labels, colors):
            fig.add_trace(go.Scatter(
                x = df[min],
                y = df[source],
                mode = "lines",
                name = label,
                stackgroup = "positive",
                line = dict(width = 0.5, color = color),
                fillcolor=color,
                hovertemplate=(
                    "Time: %{x:.0f} min"
                    f"<br>{label}: " + "%{y:,.0f} souls"
                    "<extra></extra>"
                )
            ))

        # gold lost below zero
        fig.add_trace(go.Scatter(
            x = df[min],
            y = -df[gold_lost],
            mode = "lines",
            name = "Gold Lost",
            stackgroup = "negative",
            line = dict(width = 0.5, color = "#A51414"),
            fillcolor = "rgba(165, 20, 20)",
            hovertemplate = (
                "Time: %{x:.0f} min"
                "<br>Gold Lost: %{customdata:,.0f} souls"
                "<extra></extra>"
            ),
            customdata = df[gold_lost]
        ))

        # total net worth
        fig.add_trace(go.Scatter(
            x = df[min],
            y = df[networth],
            mode = "lines",
            name = "Total Net Worth",
            line = dict(color = "#222222", width = 2),
            hovertemplate = (
                "Time: %{x:.0f} min"
                "<br>Net Worth: %{y:,.0f} souls"
                "<extra></extra>"
            )
        ))

        fig.update_layout(
            title = "Net Worth and Sources over Match Duration",
            xaxis_title = "Match Time (Minutes)",
            yaxis_title = "Souls",
            template = "plotly_white",
            height = 500,
            hovermode = "x unified",
            legend = dict(
                orientation = "h",
                yanchor = "bottom",
                y=1.02,
                xanchor = "left",
                x = 0
            )
        )

        fig.update_xaxes(showgrid = True, gridcolor = "lightgray")
        fig.update_yaxes(
            showgrid = True,
            gridcolor = "lightgray",
            zeroline = True,
            zerolinecolor = "gray"
        )

        return fig
        
    # figure to display SHAP contributions for a player towards win probability
    def plotSHAP(df):
        fig = px.bar(
        df,
        x = "Contribution",
        y = "Feature",
        orientation = "h",
        color = "Impact",
        color_discrete_map = {
            "Positive": "#4c8f31",
            "Negative": "#A51414"
        }
        )

        fig.update_layout(
            title = "Player SHAP Contributions",
            xaxis_title = "Contribution to Predicted Win Probability",
            yaxis_title = None,
            xaxis = dict(
                zeroline = True,
                zerolinewidth = 2,
                zerolinecolor = "gray"
            ),
            showlegend = False,
            height = 400
        )

        return fig