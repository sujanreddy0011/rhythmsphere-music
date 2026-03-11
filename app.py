import streamlit as st
import numpy as np
import tensorflow as tf
import librosa
import librosa.display
import pandas as pd
import matplotlib.pyplot as plt
import random
import requests

from sklearn.metrics.pairwise import cosine_similarity
from streamlit_lottie import st_lottie
from streamlit_option_menu import option_menu
from youtubesearchpython import VideosSearch


# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="RhythmSphere",
    page_icon="🎧",
    layout="wide"
)

# ---------------------------------------------------
# SPOTIFY PREMIUM CSS
# ---------------------------------------------------
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@400;600;700&display=swap');

html, body, [class*="css"]{
font-family: 'Montserrat', sans-serif;
}

/* Spotify gradient background */

.stApp{
background:
radial-gradient(circle at 20% 20%, rgba(29,185,84,0.25), transparent 40%),
radial-gradient(circle at 80% 80%, rgba(29,185,84,0.20), transparent 40%),
linear-gradient(180deg,#000000,#121212);
background-attachment:fixed;
}

/* Sidebar */

section[data-testid="stSidebar"]{
background:#000000;
}

/* Cards */

.card{
background:rgba(255,255,255,0.05);
padding:25px;
border-radius:18px;
border:1px solid rgba(255,255,255,0.1);
box-shadow:0 10px 40px rgba(0,0,0,0.7);
}

/* Buttons */

.stButton>button{
background:#1DB954;
color:white;
border:none;
border-radius:30px;
padding:10px 25px;
font-weight:600;
}

.stButton>button:hover{
background:#1ed760;
}

/* Album hover */

.album{
background:#181818;
border-radius:12px;
padding:15px;
transition:0.3s;
}

.album:hover{
background:#282828;
transform:translateY(-5px);
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------
# SESSION STATE
# ---------------------------------------------------
if "current_video" not in st.session_state:
    st.session_state.current_video=None

if "genre_history" not in st.session_state:
    st.session_state.genre_history=[]

if "recent_songs" not in st.session_state:
    st.session_state.recent_songs=[]


# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("gerne_model.h5")

model=load_model()


# ---------------------------------------------------
# SIDEBAR MENU
# ---------------------------------------------------
with st.sidebar:

    selected = option_menu(
        menu_title="🎧 RhythmSphere",
        options=[
            "Home",
            "Search Music",
            "Trending",
            "Recommended",
            "Recently Played",
            "Chatbot"
        ],
        icons=[
            "house",
            "search",
            "fire",
            "stars",
            "clock-history",
            "robot"
        ],
        menu_icon="headphones",
        default_index=0
    )


# ---------------------------------------------------
# HOME
# ---------------------------------------------------
if selected=="Home":

    st.title("🎸 RhythmSphere")

    st.markdown("""
    <div class="card">
    <h2>Blend Audio And Video Streaming Platform</h2>
    Upload a song to predict its genre and explore music insights.
    </div>
    """,unsafe_allow_html=True)

    def load_lottieurl(url):
        r=requests.get(url)
        if r.status_code!=200:
            return None
        return r.json()

    anime="https://assets10.lottiefiles.com/private_files/lf30_fjln45y5.json"

    col1,col2,col3=st.columns([1,2,1])

    with col2:
        st_lottie(load_lottieurl(anime),height=300)

    st.markdown("---")

    audio_file=st.file_uploader("Upload .wav file",type=["wav"])

    if st.button("Predict Genre"):

        if audio_file:

            st.audio(audio_file)

            audio,sr=librosa.load(audio_file)

            mfccs=np.mean(
                librosa.feature.mfcc(y=audio,sr=sr,n_mfcc=40).T,
                axis=0
            )

            x=np.array([mfccs])
            x=np.reshape(x,(x.shape[0],10,4,1))

            pred=model.predict(x)
            pred=np.round_(pred)

            genres={
            'blues':0,'classical':1,'country':2,'disco':3,
            'hiphop':4,'jazz':5,'metal':6,'pop':7,
            'reggae':8,'rock':9
            }

            a,b=np.where(pred==1)

            for g,c in genres.items():

                if c==b[0]:

                    st.success("Predicted Genre: "+g.upper())
                    st.session_state.genre_history.append(g)
                    predicted_genre=g

            st.subheader("Waveform")

            fig,ax=plt.subplots()
            librosa.display.waveshow(audio,sr=sr,ax=ax)
            st.pyplot(fig)

            st.subheader("Spectrogram")

            X=librosa.stft(audio)
            Xdb=librosa.amplitude_to_db(abs(X))

            fig2,ax2=plt.subplots()

            img=librosa.display.specshow(
                Xdb,
                sr=sr,
                x_axis='time',
                y_axis='hz',
                ax=ax2
            )

            fig2.colorbar(img)
            st.pyplot(fig2)

            st.subheader("Playlist Generator")

            df=pd.read_csv("dataset/features_30_sec.csv")

            playlist=df[df["label"]==predicted_genre]["filename"].tolist()

            playlist=random.sample(playlist,min(5,len(playlist)))

            for song in playlist:
                st.write("🎧",song)

            st.subheader("Similar Songs")

            song_names=df["filename"]
            features=df.filter(regex="mfcc")

            similarity=cosine_similarity([mfccs],features.values)

            idx=similarity[0].argsort()[-6:][::-1]

            for i in idx:
                st.write("🎼",song_names[i])


# -----------------------------
# SONG SEARCH + STREAM PLAYER
# -----------------------------
# ---------------------------------------------------
# SEARCH MUSIC
# ---------------------------------------------------
elif selected == "Search Music":

    # player state
    if "current_video" not in st.session_state:
        st.session_state.current_video = None

    if "search_results" not in st.session_state:
        st.session_state.search_results = []

    st.header("🔎 Search and Play Any Song")

    song_query = st.text_input("Search any song (Telugu / Hindi / English etc.)")

    if st.button("Search Song"):

        if song_query:

            try:

                with st.spinner("Searching songs..."):

                    videosSearch = VideosSearch(song_query, limit=6)

                    st.session_state.search_results = videosSearch.result()["result"]

            except:
                st.error("Search failed. Please try again.")

    # show results
    if st.session_state.search_results:

        st.subheader("🎵 Search Results")

        cols = st.columns(3)

        for i, video in enumerate(st.session_state.search_results):

            title = video["title"]
            thumbnail = video["thumbnails"][0]["url"]
            video_id = video["id"]

            with cols[i % 3]:

                st.image(thumbnail)
                st.write(title)

                if st.button("▶ Play", key=f"play_{i}"):

                    st.session_state.current_video = video_id


    # player
    if st.session_state.current_video:

        st.markdown("---")
        st.subheader("🎧 Now Playing")

        video_url = f"https://www.youtube.com/watch?v={st.session_state.current_video}"

        st.video(video_url)


# ---------------------------------------------------
# TRENDING
# ---------------------------------------------------
elif selected=="Trending":

    st.header("🔥 Trending Songs")

    trending=[
        "Butta Bomma",
        "Naatu Naatu",
        "Kalaavathi",
        "Oo Antava",
        "Arabic Kuthu",
        "Samajavaragamana"
    ]

    cols=st.columns(3)

    for i,song in enumerate(trending):

        with cols[i%3]:

            if st.button(song):

                videosSearch=VideosSearch(song,limit=1)
                result=videosSearch.result()["result"][0]

                st.session_state.current_video=result["id"]
                st.session_state.recent_songs.append(song)


# ---------------------------------------------------
# RECOMMENDED
# ---------------------------------------------------
elif selected=="Recommended":

    st.header("🤖 AI Recommendations")

    if st.session_state.genre_history:

        last=st.session_state.genre_history[-1]

        st.write("Because you like",last)

        rec={
            "rock":["Linkin Park","Nirvana","AC/DC"],
            "pop":["Taylor Swift","Ed Sheeran","Ariana Grande"],
            "jazz":["Miles Davis","John Coltrane"],
            "hiphop":["Drake","Eminem","Travis Scott"]
        }

        for song in rec.get(last,[]):

            if st.button(song):

                videosSearch=VideosSearch(song,limit=1)
                result=videosSearch.result()["result"][0]

                st.session_state.current_video=result["id"]
                st.session_state.recent_songs.append(song)

    else:

        st.info("Listen to some music first.")


# ---------------------------------------------------
# RECENTLY PLAYED
# ---------------------------------------------------
elif selected=="Recently Played":

    st.header("🎧 Recently Played")

    if st.session_state.recent_songs:

        for song in reversed(st.session_state.recent_songs):
            st.write("🎵",song)

    else:

        st.info("No songs played yet.")


# ---------------------------------------------------
# CHATBOT
# ---------------------------------------------------
elif selected=="Chatbot":

    st.header("🤖 Music Chatbot")

    prompt=st.chat_input("Ask about music")

    if prompt:

        text=prompt.lower()

        if "rock" in text:
            st.write("Rock music uses guitars and strong rhythm.")
        elif "jazz" in text:
            st.write("Jazz focuses on improvisation.")
        else:
            st.write("Music genres classify songs by rhythm and style.")


# -----------------------------
# PLAYER
# -----------------------------
if st.session_state.current_video:

    st.markdown("---")
    st.subheader("🎧 Now Playing")

    video_url = f"https://www.youtube.com/watch?v={st.session_state.current_video}"

    st.video(video_url)