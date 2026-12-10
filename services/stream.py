def start_stream(socketio, df):

    def stream():
        while True:
            row = df.sample(1).iloc[0]

            socketio.emit("live_update", {
                "performance": float(row.iloc[0]),
                "risk": "SAFE" if row.iloc[0] > 0 else "RISK"
            })

            socketio.sleep(2)

    socketio.start_background_task(stream)