# LEO-HAP-Ground Station simulator

    pip install -r requirements.txt
    streamlit run app.py

- `model.py`: equations (orbit, link budget, BER, outage, throughput, Monte Carlo)
- `sim.py`: simulation pipeline
- `app.py`: Streamlit interface
- `defaults.py`: default scenario (ground station at NED University, Karachi)
- `METHODOLOGY.md`: methodology, inputs, outputs, steps, equations, assumptions
- `data/`: your CelesTrak CSV files

Coastlines on the 3D globe are downloaded when the app runs, so it needs internet for them.
