import streamlit as st
import numpy as np
import pandas as pd
import time
import json
import plotly.express as px

# Import custom models, this allows for easier and cleaner use of streamlit dashboard,
# alongside better maintenance and readability.
from modules.visualizer import deadlockVisualizer
from modules import matchsearch
from modules import winPredictor


# function to pull match roster via live Deadlock API
def get_player_matches(match_id):
    info = matchsearch.fetch_match_metadata(match_id)
    return matchsearch.get_match_roster(info) if info else pd.DataFrame()

# function to gather player time-series stats via live Deadlock API
def get_match_info(hero_id, team, match_id):
    info = matchsearch.fetch_match_metadata(match_id)
    return matchsearch.get_player_timeseries(
        info,
        hero_id = hero_id,
        team = team
    ) if info else pd.DataFrame()

# function to make a graph using modules from visualizer code
# used to stop repeating code 
def makeGraph(match_info, stats, name):
    stats = stats
    name = name
    
    fig = deadlockVisualizer.plotPlayerStats(
        min = match_info["minutes"].to_numpy(), 
        stat = match_info[stats].to_numpy(),
        stat_name = name)
    return fig

# initialize session state to save data when running
defaults = {
    "match_id": None,
    "team_id": None,
    "hero_id": None,
    "matches": None,
    "playerInfo": None,
    "predictions": None,
    "predicted_player": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# removes awkward padding before the title
# changes search bar color
st.markdown(
    body="""
    <style>
        .block-container {
            padding-top: 25px;
        }

        /* Match ID input */
        [data-testid="stSidebar"] input {
            background-color: #ffffff !important;
            color: #222222 !important;
            caret-color: #222222 !important;
        }
        
    </style>
""", unsafe_allow_html=True
)

# title and description on main page
st.title("Player Stat Analysis")
st.markdown("This app allows players to look up matches they have played, see stats over time in the game, and view predicted win rates. With this you can see what may have turned the tide at different points of gameplay, improving your strategies and become a better player!")
st.caption("This process takes a few seconds to load, please be patient while the data is being processed.")
# Create input for player info to allow searching stats/games
st.sidebar.header("Match Search")

match_id = st.sidebar.text_input("Please enter a valid Deadlock match ID")

# logic to let players search for their matches
if st.sidebar.button("Search", type = "secondary", icon = ":material/database_search:"):
    if not match_id.strip():
        st.sidebar.error("Match ID not valid.")
    elif not match_id.strip().isdigit():
        st.sidebar.error("Match ID must be numeric.")
    else:
        st.session_state.match_id = int(match_id)
        
        matches = get_player_matches(match_id = st.session_state.match_id) # change when file finished
        
        st.session_state.matches = matches
        st.session_state.playerInfo = None
        st.session_state.hero_id = None
        st.session_state.team_id = None
        st.session_state.playerInfo = None
    
def get_random_matches(limit=5):
    rand_id = matchsearch.pick_random_match_id()
    return pd.DataFrame({"match_id": [rand_id]}) if rand_id is not None else pd.DataFrame()
    
if st.sidebar.button("Pick Random Match", type="secondary", icon=":material/shuffle:"):
    random_df = get_random_matches(limit=1)
    if not random_df.empty:
        rand_id = int(random_df["match_id"].iloc[0])
        st.session_state.match_id = rand_id
        st.session_state.matches = get_player_matches(match_id=rand_id)
        st.session_state.playerInfo = None
        st.session_state.hero_id = None
        st.session_state.team_id = None
        st.rerun()

# logic to let players select matches
# gathers info from matches for graphing
if st.session_state.match_id is not None:
    if st.session_state.matches is not None:
        
        matches = st.session_state.matches
        st.sidebar.caption(f"Found {len(matches)} players for match with ID: {match_id}")
        
        if matches.empty:
            st.info("No matches with this ID in the dataset.")
        else:
            st.sidebar.subheader("Match History")
            
            # create a selectable dataframe with match information
            
            with st.sidebar.spinner("Loading info"):
                time.sleep(1)
            event = st.sidebar.dataframe(
                    matches[["match_id", "hero", "team",  "outcome"]],
                    use_container_width = True,
                    hide_index = True,
                    on_select = "rerun",
                    selection_mode = "single-row",
                    column_config = {
                    "match_id": st.column_config.NumberColumn("Match ID"),
                    "hero": st.column_config.TextColumn("Hero"),
                    "team": st.column_config.TextColumn("Team"),
                    "outcome": st.column_config.TextColumn("Outcome")
                }
            )
            
            if event.selection.rows:
                
                selected_row = event.selection.rows[0]
            
                selected_player = matches.iloc[selected_row]
                
                selected_hero = int(selected_player["hero_id"])
                selected_team = selected_player["team"]
                
                # creates session state info when a new hero/team is selected
                if (
                    selected_hero != st.session_state.hero_id 
                    or selected_team != st.session_state.team_id):
                        st.session_state.hero_id = selected_hero
                        st.session_state.team_id = selected_team
                    
                        st.sidebar.caption(f"SELECTED HERO: {matches['hero'].iloc[selected_row]}")
                        
                    
                        st.session_state.playerInfo = get_match_info(
                            hero_id = selected_hero,
                            team = selected_team, 
                            match_id = st.session_state.match_id)
            else:
                st.session_state.hero_id = None
                st.session_state.team_id = None
                st.session_state.playerInfo = None
                
# logic which runs after match is selected, performs graphing and information lookup
if (
    st.session_state.playerInfo is not None
    and not st.session_state.playerInfo.empty
):

    current_player = (
        st.session_state.match_id,
        st.session_state.hero_id,
        st.session_state.team_id
    )

    if (
        st.session_state.predictions is None
        or st.session_state.predicted_player != current_player
    ):

        match_info_raw = matchsearch.fetch_match_metadata(st.session_state.match_id)
        st.session_state.predictions = winPredictor.predict_match_from_metadata(
            match_info_raw,
            player_team=st.session_state.team_id,
            player_hero=st.session_state.hero_id
        ) if match_info_raw else pd.DataFrame()

        st.session_state.predicted_player = current_player

    predictions = st.session_state.predictions

    if predictions is None or predictions.empty:
        st.warning("Not enough historical data to generate predictions.")

    else:
        # Convert to pandas only for plotting
        plot_df = predictions

        minutes = plot_df["stat_time_stamp_s"] / 60
        prob = plot_df["player_win_prob"]

        team = st.session_state.team_id
        winner = plot_df["winning_team"].iloc[0]

        fig = deadlockVisualizer.plotWinChance(
            matchID = st.session_state.match_id,
            prob = prob,
            min = minutes,
            team = team,
            winner = winner
        )

        st.plotly_chart(fig)

        # Timestamp selection
        timestamp_labels = {
            row["stat_time_stamp_s"]: f'{row["elapsed_min"]:.0f} min'
            for _, row in predictions.iterrows()
        }

        timestamps = list(timestamp_labels.keys())

        if len(timestamps) > 1:
            selected_timestamp = st.select_slider(
                "Select a timestamp to view SHAP contributions to your team's win probability",
                options=timestamps,
                format_func=lambda ts: timestamp_labels[ts]
            )
        else:
            selected_timestamp = timestamps[0]

        # get prediction at selected timestamp
        selected_row = (
            predictions
            .loc[predictions["stat_time_stamp_s"] == selected_timestamp]
            .iloc[0]
        )
        
        hero_name = winPredictor.ALL_HEROES.get(
            int(selected_row["hero_id"]),
            "Unknown Hero"
        )
        # display selected timestamp
        st.subheader(
            f"{hero_name} Impact at {selected_row['elapsed_min']:.0f} minutes"
        )

        # extract SHAP contributions
        drivers = json.loads(selected_row["player_top_drivers"])

        driver_df = pd.DataFrame([
            {
                "Feature": driver["feature"],
                "Contribution": float(driver["contribution"])
            }
            for driver in drivers
        ])

        driver_df["Impact"] = driver_df["Contribution"].apply(
            lambda x: "Positive" if x >= 0 else "Negative"
        )

        driver_df = driver_df.sort_values(
            "Contribution",
            key=abs,
            ascending=True
        )

        # diverging horizontal bar chart

        shapfig = deadlockVisualizer.plotSHAP(driver_df)

        st.plotly_chart(shapfig, use_container_width=True)

        st.session_state.predictions = predictions
        st.session_state.predicted_player = current_player
        
        st.subheader(f"Margins at {selected_row['elapsed_min']:.0f} minutes")
        player_margins = json.loads(selected_row["player_margins"])

        col1, col2 = st.columns(2)

        # create columns for each team to show impact at selected time in game
        for col, team, team_margin in [
            (col1, "Team0", selected_row["team0_margin"]),
            (col2, "Team1", selected_row["team1_margin"])
        ]:

            with col:
                st.subheader(team)
                
                st.caption(f"Team Average Margin: {team_margin:+.3f}")

                team_players = sorted(
                    [p for p in player_margins if p["team"] == team],
                    key = lambda p: p["margin"],
                    reverse = True
                )

                for player in team_players:
                    st.caption("") # used for spacing
                    st.write(f"**{player['hero_name']}**")

                    # calculate the players margin in comparison to their team avg and opponent
                    player_margin = player["margin"]

                    team_avg = (
                        selected_row["team0_margin"]
                        if player["team"] == "Team0"
                        else selected_row["team1_margin"]
                    )

                    opponent_avg = (
                        selected_row["team1_margin"]
                        if player["team"] == "Team0"
                        else selected_row["team0_margin"]
                    )
                    
                    team_diff = player_margin - team_avg
                    opp_diff = player_margin - opponent_avg

                    st.caption(
                        f"Player: {player_margin:+.3f} | "
                        f"Vs. Team Avg: {team_diff:+.3f} | "
                        f"Vs. Enemy Avg: {opp_diff:+.3f}"
                    )

                    # shows top 4 margins (absolute) based on >= 0 with conditional formatting for color
                    for feature, contribution in player["top_drivers"]:
                        color = "#2E8B57" if contribution >= 0 else "#C0392B"
                        bg = "rgba(76, 143, 49, 0.12)" if contribution >= 0 else "rgba(165, 20, 20, 0.12)"

                        st.markdown(
                            f"""
                            <div style="
                                background-color: {bg};
                                padding: 3px 8px;
                                margin: 0px 0 3px 0;
                                border-radius: 4px;
                                font-size: 13px;
                            ">
                                <b>{feature}</b>
                                <span style="float: right; color: {color};">
                                    {contribution:+.4f}
                                </span>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
    
    match_info = st.session_state.playerInfo
    # graphs for statistics

    graphCol1, graphCol2, graphCol3 = st.columns(3)
    
    graphStats = ["player_kills", "player_deaths", "player_assists"]
    graphNames = ["Kills", "Deaths", "Assists"]
    
    
    graphColumns = [graphCol1, graphCol2, graphCol3]
    
    for stats, name, col in zip(graphStats, graphNames, graphColumns):
        fig = makeGraph(match_info, stats, name)
        
        with col:
            st.plotly_chart(fig)
    
    # graph overall networth during match
    networthGraph = deadlockVisualizer.plotNetworth(match_info)
    st.plotly_chart(networthGraph)
    
        
# conditional format for when a player has no info selected
elif st.session_state.playerInfo is None:
    
    st.subheader("Please enter a Deadlock match_id and select a player from the list to view your stats",
    text_alignment = "center")