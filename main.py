import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.signal import butter, filtfilt, find_peaks
from fpdf import FPDF
import os
import datetime

# --- CONFIGURATION ---
# Standard sampling rate for many BPL/ECG machines is 500Hz or 1000Hz.
# We assume 500Hz for calculation.
SAMPLING_RATE = 500 

class ECGProcessor:
    @staticmethod
    def load_dat_file(filepath):
        """
        Reads raw binary .dat file (16-bit little-endian is standard for ECG).
        Since we lack the .hea file, we assume a continuous stream.
        """
        try:
            # Read raw binary data as 16-bit signed integers
            raw_data = np.fromfile(filepath, dtype=np.int16)
            
            # Handle 10-lead interleaving (Simplification)
            # If the file is massive, we take a slice to represent Lead II/V5 for analysis
            # Assuming the data might be interleaved, we take every 12th sample 
            # (or 1st if it's a single stream) to get a clear signal.
            # For safety in this demo, we use the raw stream but limit length.
            
            # Heuristic: If file is very large, assume interleaved.
            if len(raw_data) > 100000: 
                # Attempt to extract Channel 1 (usually Lead I or II) assuming 12 channels
                data = raw_data[::12] 
            else:
                data = raw_data

            # Normalize data to limit amplitude between -1 and 1 (approx mV)
            if np.max(np.abs(data)) > 0:
                data = data / np.max(np.abs(data))
            
            return data[:5000] # Return first 10 seconds (500Hz * 10) for clear analysis
        except Exception as e:
            return None

    @staticmethod
    def bandpass_filter(data, lowcut=0.5, highcut=50.0, fs=SAMPLING_RATE, order=2):
        """Removes baseline wander and high freq noise."""
        nyquist = 0.5 * fs
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = butter(order, [low, high], btype='band')
        y = filtfilt(b, a, data)
        return y

    @staticmethod
    def analyze_signal(signal):
        """
        Analyzes signal for HR and variability.
        Returns: Heart Rate (BPM), RR_Intervals, Variance
        """
        # Find R-peaks (prominence helps separate R from T and P waves)
        peaks, _ = find_peaks(signal, height=0.3, distance=SAMPLING_RATE/2.5)
        
        if len(peaks) < 2:
            return 0, [], 0

        # Calculate RR intervals (time between beats) in seconds
        rr_intervals = np.diff(peaks) / SAMPLING_RATE
        
        # Calculate Heart Rate
        bpm = 60 / np.mean(rr_intervals)
        
        # Calculate irregularity (Standard deviation of RR intervals)
        regularity_score = np.std(rr_intervals)
        
        return round(bpm), rr_intervals, regularity_score

class PDFReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'ECG Automated Diagnostic Report', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.set_fill_color(200, 220, 255)
        self.cell(0, 10, title, 0, 1, 'L', 1)
        self.ln(4)

    def chapter_body(self, body):
        self.set_font('Arial', '', 11)
        self.multi_cell(0, 10, body)
        self.ln()

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("MediScan: ECG Analyzer (BPL 10-Lead Compatible)")
        self.root.geometry("1000x700")
        
        # Data Stores
        self.healthy_ecg = None
        self.patient_ecg = None
        self.analysis_result = {}

        self.setup_ui()

    def setup_ui(self):
        # --- Styling ---
        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TButton", padding=6, relief="flat", background="#4a90e2", foreground="white")
        style.map("TButton", background=[('active', '#357abd')])

        # --- Header ---
        header_frame = tk.Frame(self.root, bg="#2c3e50", height=60)
        header_frame.pack(fill="x")
        tk.Label(header_frame, text="Advanced ECG Logic Analyzer", font=("Segoe UI", 18, "bold"), bg="#2c3e50", fg="white").pack(pady=10)

        # --- Control Panel ---
        control_frame = tk.Frame(self.root, pady=10)
        control_frame.pack()

        self.btn_load_healthy = ttk.Button(control_frame, text="1. Upload Healthy/Reference ECG (.dat)", command=self.load_healthy)
        self.btn_load_healthy.grid(row=0, column=0, padx=10)

        self.btn_load_patient = ttk.Button(control_frame, text="2. Upload Patient ECG (.dat)", command=self.load_patient)
        self.btn_load_patient.grid(row=0, column=1, padx=10)

        self.btn_analyze = ttk.Button(control_frame, text="3. Examine & Generate Report", command=self.examine, state="disabled")
        self.btn_analyze.grid(row=0, column=2, padx=10)

        # --- Status Bar ---
        self.status_var = tk.StringVar()
        self.status_var.set("Waiting for input...")
        lbl_status = tk.Label(self.root, textvariable=self.status_var, fg="gray", font=("Arial", 10, "italic"))
        lbl_status.pack()

        # --- Visualization Area ---
        self.plot_frame = tk.Frame(self.root)
        self.plot_frame.pack(fill="both", expand=True, padx=10, pady=10)

    def load_healthy(self):
        path = filedialog.askopenfilename(filetypes=[("DAT Files", "*.dat")])
        if path:
            raw = ECGProcessor.load_dat_file(path)
            if raw is not None:
                self.healthy_ecg = ECGProcessor.bandpass_filter(raw)
                self.status_var.set("Reference ECG Loaded.")
                messagebox.showinfo("Success", "Healthy Reference Model Loaded successfully.")
            else:
                messagebox.showerror("Error", "Could not read .dat file.")
        self.check_ready()

    def load_patient(self):
        path = filedialog.askopenfilename(filetypes=[("DAT Files", "*.dat")])
        if path:
            raw = ECGProcessor.load_dat_file(path)
            if raw is not None:
                self.patient_ecg = ECGProcessor.bandpass_filter(raw)
                self.status_var.set("Patient ECG Loaded.")
                messagebox.showinfo("Success", "Patient ECG Loaded successfully.")
            else:
                messagebox.showerror("Error", "Could not read .dat file.")
        self.check_ready()

    def check_ready(self):
        if self.healthy_ecg is not None and self.patient_ecg is not None:
            self.btn_analyze.config(state="normal")

    def examine(self):
        # 1. Analyze Signals
        ref_bpm, ref_rr, ref_reg = ECGProcessor.analyze_signal(self.healthy_ecg)
        pat_bpm, pat_rr, pat_reg = ECGProcessor.analyze_signal(self.patient_ecg)

        # 2. Comparison Logic (Difference)
        bpm_diff = pat_bpm - ref_bpm
        
        # Signal Correlation (Morphology comparison)
        # Resize to matching length for correlation
        min_len = min(len(self.healthy_ecg), len(self.patient_ecg))
        correlation = np.corrcoef(self.healthy_ecg[:min_len], self.patient_ecg[:min_len])[0, 1]
        
        # 3. Diagnostic Logic (Rule Based Engine)
        diagnosis = "Normal Sinus Rhythm"
        precautions = "Maintain healthy lifestyle."
        meds = "None."

        # Logic Chains
        if pat_bpm > 100:
            diagnosis = "Sinus Tachycardia"
            precautions = "Avoid caffeine, alcohol, and stress. Practice vagal maneuvers."
            meds = "Beta-blockers (e.g., Metoprolol) - Consult Cardiologist."
        elif pat_bpm < 60:
            diagnosis = "Sinus Bradycardia"
            precautions = "Monitor for fainting. Avoid medicines that slow heart rate."
            meds = "Atropine (only in acute setting) - Consult Cardiologist."
        
        if pat_reg > 0.1: # High variance in RR intervals
            diagnosis = "Atrial Fibrillation / Arrhythmia"
            precautions = "Stroke prevention is key. Monitor pulse daily."
            meds = "Anticoagulants (Warfarin/Apixaban), Rate control agents."

        if correlation < 0.2:
            diagnosis += " (Significant Morphology Abnormality Detected)"

        # 4. Generate PDF
        self.generate_report(pat_bpm, bpm_diff, diagnosis, precautions, meds, correlation)

        # 5. Visualize
        self.plot_ecgs()

    def plot_ecgs(self):
        # Clear previous
        for widget in self.plot_frame.winfo_children():
            widget.destroy()

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5))
        
        ax1.plot(self.healthy_ecg, color='green')
        ax1.set_title("Reference (Healthy) Signal")
        ax1.set_ylim(-1, 1)
        
        ax2.plot(self.patient_ecg, color='red')
        ax2.set_title("Patient Signal")
        ax2.set_ylim(-1, 1)

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def generate_report(self, bpm, diff, disease, precautions, meds, corr):
        pdf = PDFReport()
        pdf.add_page()
        
        # Content
        pdf.chapter_title("Analysis Results")
        result_text = (
            f"Patient Heart Rate: {bpm} BPM\n"
            f"Difference from Baseline: {diff} BPM\n"
            f"Signal Similarity Score: {round(corr * 100, 2)}% match with healthy profile."
        )
        pdf.chapter_body(result_text)

        pdf.chapter_title("Diagnostic Prediction")
        pdf.set_text_color(150, 0, 0)
        pdf.chapter_body(disease)
        pdf.set_text_color(0, 0, 0)

        pdf.chapter_title("Recommended Precautions")
        pdf.chapter_body(precautions)

        pdf.chapter_title("Suggested Medication Classes")
        pdf.chapter_body(meds)
        
        pdf.ln(10)
        pdf.set_font("Arial", "I", 10)
        pdf.multi_cell(0, 10, "DISCLAIMER: This report is generated by an automated AI algorithm. It does not replace professional medical advice. Please consult a doctor.")

        # Save
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ECG_Report_{timestamp}.pdf"
        try:
            pdf.output(filename)
            messagebox.showinfo("Report Generated", f"Diagnosis Complete!\nPDF saved as: {filename}")
            os.startfile(filename) # Open the file automatically (Windows)
        except Exception as e:
            messagebox.showerror("Error", f"Could not save PDF: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()