import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import random
import os

# yeh libraries assignment mein likhi hain - NumPy, Pandas, Scikit-learn
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ============================================================
# System Configuration
# ============================================================

DOMAINS = ["Computer Science", "Artificial Intelligence", "Business Analytics",
           "Software Engineering", "Electrical Engineering"]

BATCHES = [19, 20, 21, 22, 23]

DOMAIN_SHORT = {
    "Computer Science": "CS", "Artificial Intelligence": "AI",
    "Business Analytics": "BA", "Software Engineering": "SE",
    "Electrical Engineering": "EE"
}

# exam sessions - kyunke 2400+ students ek waqt mein 30 rooms mein nahi baith sakte
SESSIONS = ["Morning", "Afternoon", "Evening"]

# ============================================================
# 1. Data Collection - student, room, faculty data
# ============================================================

def generate_student_data():
    """~2400-2500 students ka data banao across 5 domains and 5 batches"""
    students = []
    sid = 1

    # har batch x domain mein kitne students hain
    dist = {
        19: {"Computer Science": 110, "Artificial Intelligence": 85,
             "Business Analytics": 70, "Software Engineering": 95, "Electrical Engineering": 80},
        20: {"Computer Science": 120, "Artificial Intelligence": 90,
             "Business Analytics": 75, "Software Engineering": 100, "Electrical Engineering": 85},
        21: {"Computer Science": 115, "Artificial Intelligence": 95,
             "Business Analytics": 80, "Software Engineering": 105, "Electrical Engineering": 75},
        22: {"Computer Science": 105, "Artificial Intelligence": 80,
             "Business Analytics": 65, "Software Engineering": 90, "Electrical Engineering": 70},
        23: {"Computer Science": 100, "Artificial Intelligence": 75,
             "Business Analytics": 60, "Software Engineering": 85, "Electrical Engineering": 65},
    }

    first_names = ["Ahmed", "Ali", "Hassan", "Usman", "Bilal", "Hamza", "Zain",
                   "Fatima", "Ayesha", "Maryam", "Sana", "Hira", "Noor", "Iqra",
                   "Omar", "Fahad", "Saad", "Waqas", "Tariq", "Kashif", "Imran",
                   "Asad", "Rehan", "Danish", "Kamran", "Rizwan", "Junaid", "Faisal",
                   "Sadia", "Rabia", "Amna", "Zara", "Maham", "Laiba", "Kiran"]
    last_names = ["Khan", "Ahmed", "Ali", "Hassan", "Malik", "Butt", "Sheikh",
                  "Iqbal", "Raza", "Siddiqui", "Qureshi", "Chaudhry", "Aslam",
                  "Farooq", "Javed", "Hussain", "Rehman", "Akram", "Tahir", "Nawaz"]

    for batch in BATCHES:
        for domain in DOMAINS:
            count = dist[batch][domain]
            for i in range(count):
                name = random.choice(first_names) + " " + random.choice(last_names)
                roll = f"{batch}{DOMAIN_SHORT[domain]}-{str(sid).zfill(4)}"
                students.append({
                    "StudentID": sid, "Name": name, "RollNumber": roll,
                    "Batch": batch, "Domain": domain
                })
                sid += 1

    return pd.DataFrame(students)


def generate_room_data():
    """30 rooms with varying capacities (25 to 35)"""
    rooms = []
    for i in range(1, 31):
        if i <= 5:
            cap = 25
        elif i <= 20:
            cap = 30
        else:
            cap = 35
        rooms.append({"RoomID": i, "RoomName": f"Room-{str(i).zfill(2)}", "Capacity": cap})
    return pd.DataFrame(rooms)


def generate_faculty_data():
    """har domain ke faculty members"""
    faculty = []
    fid = 1
    names = {
        "Computer Science": ["Dr. Amir Shahzad", "Prof. Khalid Mahmood", "Dr. Saima Nazir",
            "Dr. Umar Farooq", "Prof. Nadia Akram", "Dr. Tahir Abbas",
            "Prof. Asim Kamal", "Dr. Farhana Jabeen", "Dr. Kamran Abid", "Prof. Sohail Ahmad"],
        "Artificial Intelligence": ["Dr. Zubair Khan", "Prof. Rafia Mumtaz", "Dr. Adeel Baig",
            "Dr. Samina Khalid", "Prof. Waqar Mahmood", "Dr. Hina Gul",
            "Dr. Irfan Ahmed", "Prof. Mehwish Anwar"],
        "Business Analytics": ["Dr. Naveed Akhtar", "Prof. Amina Sarwar", "Dr. Bilal Hashmi",
            "Dr. Fouzia Perveen", "Prof. Qasim Raza", "Dr. Nazia Parveen",
            "Dr. Yasir Mehmood", "Prof. Saima Rauf"],
        "Software Engineering": ["Dr. Junaid Qadir", "Prof. Lubna Farooqi", "Dr. Shahid Anwar",
            "Dr. Madiha Shah", "Prof. Tanveer Ahmed", "Dr. Bushra Naz",
            "Dr. Atif Ishaq", "Prof. Noreen Jamil", "Dr. Rehan Akbar"],
        "Electrical Engineering": ["Dr. Farrukh Saleem", "Prof. Gulnaz Bano", "Dr. Nadeem Abbas",
            "Dr. Rubina Vohra", "Prof. Zahid Mehmood", "Dr. Shazia Kousar",
            "Dr. Moazzam Ali", "Prof. Sumbal Naz"],
    }
    for domain, name_list in names.items():
        for name in name_list:
            faculty.append({"FacultyID": fid, "Name": name, "Domain": domain})
            fid += 1
    return pd.DataFrame(faculty)


# ============================================================
# 2. Data Preprocessing
# clean and prepare data for K-Means
# ============================================================

def preprocess_data(students_df):
    """data ko K-Means ke liye tayyar karo - encoding aur scaling"""
    df = students_df.copy()

    # domain ko number mein convert karo
    le = LabelEncoder()
    df["DomainEncoded"] = le.fit_transform(df["Domain"])

    # batch ko bhi normalize karo
    df["BatchNorm"] = df["Batch"] - df["Batch"].min()

    # har student ko apne group mein ek index do
    # isse K-Means ko zyada clusters banane mein madad milegi
    df["GroupIndex"] = df.groupby(["Domain", "Batch"]).cumcount()

    # features select karo
    features = df[["DomainEncoded", "BatchNorm", "GroupIndex"]].values

    # StandardScaler se normalize karo - important for K-Means
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    return df, features_scaled, le


# ============================================================
# 3. K-Means Clustering
# students ko groups mein divide karo
# ============================================================

def perform_clustering(students_df, rooms_df):
    """
    K-Means clustering lagao.
    Number of clusters = total capacity ke hisaab se rooms fill ho sakein
    """
    df, features, le = preprocess_data(students_df)

    total_students = len(df)
    total_capacity = rooms_df["Capacity"].sum()

    # kitne sessions chahiye sab students ko cover karne ke liye
    n_sessions = max(1, int(np.ceil(total_students / total_capacity)))

    # total clusters = rooms × sessions (roughly)
    n_clusters = min(len(rooms_df) * n_sessions, total_students // 5)

    # K-Means chalao
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
    df["Cluster"] = kmeans.fit_predict(features)

    return df, kmeans, n_sessions


# ============================================================
# 4. Seating Plan Generation
# clusters ko rooms aur sessions mein assign karo
# ============================================================

def generate_seating_plan(clustered_df, rooms_df, n_sessions):
    """
    Students ko rooms mein baithao.
    Multiple sessions use karo agar students zyada hain.
    Room capacity exceed nahi honi chahiye.
    """
    seating = []

    # rooms ko list mein rakkho with capacity
    rooms_list = rooms_df.to_dict("records")

    # clusters ko size ke hisaab se sort karo
    cluster_groups = clustered_df.groupby("Cluster")
    cluster_order = cluster_groups.size().sort_values(ascending=False).index.tolist()

    # har cluster ke students ko ek list mein daalo
    all_students = []
    for cid in cluster_order:
        group = cluster_groups.get_group(cid)
        for _, student in group.iterrows():
            all_students.append(student.to_dict())

    # ab students ko rooms mein assign karo session by session
    student_idx = 0
    session_idx = 0

    while student_idx < len(all_students):
        session_name = SESSIONS[session_idx % len(SESSIONS)]

        for room in rooms_list:
            if student_idx >= len(all_students):
                break

            room_cap = room["Capacity"]

            for seat in range(room_cap):
                if student_idx >= len(all_students):
                    break

                s = all_students[student_idx]
                seating.append({
                    "StudentID": s["StudentID"],
                    "Name": s["Name"],
                    "RollNumber": s["RollNumber"],
                    "Batch": s["Batch"],
                    "Domain": s["Domain"],
                    "Cluster": s["Cluster"],
                    "Session": session_name,
                    "RoomID": room["RoomID"],
                    "RoomName": room["RoomName"],
                    "RoomCapacity": room["Capacity"],
                })
                student_idx += 1

        session_idx += 1

    return pd.DataFrame(seating)


# ============================================================
# 5. Faculty Allocation
# har room+session mein relevant faculty assign karo
# ============================================================

def allocate_faculty(seating_df, faculty_df):
    """har room mein domain expert faculty lagao"""
    allocation = []
    faculty_usage = {fid: 0 for fid in faculty_df["FacultyID"]}

    # har unique (session, room) combination ke liye
    combos = seating_df.groupby(["Session", "RoomID"])

    for (session, room_id), group in combos:
        room_name = group["RoomName"].values[0]
        domain_counts = group["Domain"].value_counts()
        primary_domain = domain_counts.index[0]

        # is domain ki sabse kam busy faculty dhundo
        domain_faculty = faculty_df[faculty_df["Domain"] == primary_domain]
        if len(domain_faculty) > 0:
            # sabse kam assignments wali faculty lo
            best_fid = None
            best_usage = float("inf")
            for _, fac in domain_faculty.iterrows():
                if faculty_usage[fac["FacultyID"]] < best_usage:
                    best_usage = faculty_usage[fac["FacultyID"]]
                    best_fid = fac["FacultyID"]
            chosen = faculty_df[faculty_df["FacultyID"] == best_fid].iloc[0]
        else:
            # koi bhi available faculty assign karo
            chosen = faculty_df.iloc[random.randint(0, len(faculty_df) - 1)]

        faculty_usage[chosen["FacultyID"]] = faculty_usage.get(chosen["FacultyID"], 0) + 1

        allocation.append({
            "Session": session,
            "RoomID": room_id,
            "RoomName": room_name,
            "FacultyName": chosen["Name"],
            "FacultyDomain": chosen["Domain"],
            "StudentCount": len(group),
            "DomainsInRoom": ", ".join(domain_counts.index.tolist()),
            "BatchesInRoom": ", ".join(map(str, sorted(group["Batch"].unique()))),
        })

    return pd.DataFrame(allocation)


# ============================================================
# 6. Report Generation
# ============================================================

def generate_report(students_df, seating_df, faculty_df_alloc, rooms_df):
    """summary report text mein banao"""
    L = []
    L.append("=" * 65)
    L.append("    AUTOMATED EXAM MANAGEMENT SYSTEM - REPORT")
    L.append("    National University of Computer & Emerging Sciences")
    L.append("=" * 65)
    L.append("")

    L.append("1. OVERALL STATISTICS")
    L.append("-" * 40)
    L.append(f"   Total Students: {len(students_df)}")
    L.append(f"   Total Rooms: {len(rooms_df)}")
    L.append(f"   Domains: {', '.join(DOMAINS)}")
    L.append(f"   Batches: {', '.join(map(str, BATCHES))}")
    L.append("")

    L.append("2. STUDENTS BY DOMAIN")
    L.append("-" * 40)
    for domain, count in students_df["Domain"].value_counts().items():
        L.append(f"   {domain}: {count}")
    L.append("")

    L.append("3. STUDENTS BY BATCH")
    L.append("-" * 40)
    for batch, count in students_df["Batch"].value_counts().sort_index().items():
        L.append(f"   Batch {batch}: {count}")
    L.append("")

    if seating_df is not None and len(seating_df) > 0:
        L.append("4. SEATING PLAN (by Session)")
        L.append("-" * 40)
        for session in seating_df["Session"].unique():
            sess_data = seating_df[seating_df["Session"] == session]
            L.append(f"\n   --- {session} Session ---")
            L.append(f"   Students: {len(sess_data)}")
            room_groups = sess_data.groupby("RoomName")
            for room_name in sorted(room_groups.groups.keys()):
                rg = room_groups.get_group(room_name)
                cap = rg["RoomCapacity"].values[0]
                doms = ", ".join(sorted(rg["Domain"].unique()))
                L.append(f"   {room_name}: {len(rg)}/{cap} | {doms}")
        L.append("")

    if faculty_df_alloc is not None and len(faculty_df_alloc) > 0:
        L.append("5. FACULTY ALLOCATION")
        L.append("-" * 40)
        for _, row in faculty_df_alloc.iterrows():
            L.append(f"   [{row['Session']}] {row['RoomName']}: "
                     f"{row['FacultyName']} ({row['FacultyDomain']}) "
                     f"- {row['StudentCount']} students")
        L.append("")

    L.append("=" * 65)
    L.append("                  END OF REPORT")
    L.append("=" * 65)
    return "\n".join(L)


# ============================================================
# GUI - Tkinter Interface
# ============================================================

class ExamManagementGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Automated Exam Management System")
        self.root.geometry("1100x700")

        # macOS dark mode fix - sab colors explicitly set karo
        self.BG = "#FFFFFF"        # white background
        self.FG = "#1a1a1a"        # dark text color - clearly visible
        self.HDR_BG = "#2C3E6B"    # header blue
        self.BTN_BG = "#4A90D9"    # button blue
        self.LIGHT_BG = "#F0F4F8"  # light gray-blue background
        self.ACCENT = "#1F3864"    # dark blue for headings

        self.root.configure(bg=self.LIGHT_BG)

        self.students_df = None
        self.rooms_df = None
        self.faculty_df = None
        self.clustered_df = None
        self.seating_df = None
        self.faculty_alloc_df = None
        self.n_sessions = 1

        # ttk style configure karo - taake dark mode mein bhi sahi dikhe
        self.style = ttk.Style()
        try:
            self.style.theme_use("clam")  # clam theme is cross-platform friendly
        except:
            pass

        # Treeview styling - dark text on white background
        self.style.configure("Treeview",
                             background="white",
                             foreground="black",
                             fieldbackground="white",
                             font=("Arial", 10))
        self.style.configure("Treeview.Heading",
                             background="#D6E4F0",
                             foreground="black",
                             font=("Arial", 10, "bold"))
        self.style.map("Treeview",
                       background=[("selected", "#4A90D9")],
                       foreground=[("selected", "white")])

        # Notebook tab styling
        self.style.configure("TNotebook", background=self.LIGHT_BG)
        self.style.configure("TNotebook.Tab",
                             background="#D6E4F0",
                             foreground="black",
                             padding=[12, 6],
                             font=("Arial", 10))
        self.style.map("TNotebook.Tab",
                       background=[("selected", "white")],
                       foreground=[("selected", "black")])

        self.setup_gui()

    def setup_gui(self):
        """GUI layout banao"""
        # Header - dark blue with white text
        hdr = tk.Frame(self.root, bg=self.HDR_BG, height=55)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="Automated Exam Management System",
                 font=("Arial", 16, "bold"), fg="white", bg=self.HDR_BG).pack(pady=12)

        # Buttons - light background frame
        bf = tk.Frame(self.root, bg=self.LIGHT_BG, pady=6)
        bf.pack(fill="x")

        btns = [
            ("1. Generate Data", self.step_generate),
            ("2. Run K-Means", self.step_cluster),
            ("3. Seating Plan", self.step_seating),
            ("4. Assign Faculty", self.step_faculty),
            ("5. View Report", self.step_report),
            ("Export CSV", self.export_csv),
        ]
        for text, cmd in btns:
            b = tk.Button(bf, text=text, command=cmd, font=("Arial", 9, "bold"),
                          width=16, height=2,
                          bg=self.BTN_BG, fg="white",
                          activebackground=self.HDR_BG, activeforeground="white",
                          highlightbackground=self.BTN_BG,  # macOS button border fix
                          relief="raised", bd=2)
            b.pack(side="left", padx=4)

        # Tabs - white background
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=8, pady=8)

        self.tab1 = tk.Frame(self.nb, bg=self.BG)
        self.tab2 = tk.Frame(self.nb, bg=self.BG)
        self.tab3 = tk.Frame(self.nb, bg=self.BG)
        self.tab4 = tk.Frame(self.nb, bg=self.BG)
        self.tab5 = tk.Frame(self.nb, bg=self.BG)

        self.nb.add(self.tab1, text="  Data Overview  ")
        self.nb.add(self.tab2, text="  K-Means Clustering  ")
        self.nb.add(self.tab3, text="  Seating Plan  ")
        self.nb.add(self.tab4, text="  Faculty Allocation  ")
        self.nb.add(self.tab5, text="  Report  ")

        # Status bar at bottom
        self.status = tk.StringVar(value="Ready - Click 'Generate Data' to begin")
        tk.Label(self.root, textvariable=self.status, font=("Arial", 9),
                 bg="#D6E4F0", fg="black", anchor="w", padx=10,
                 relief="sunken").pack(fill="x", side="bottom")

    # ── helper: clear tab ──
    def clear(self, tab):
        for w in tab.winfo_children():
            w.destroy()

    # ── helper: create scrollable treeview ──
    def make_tree(self, parent, columns, height=16):
        frame = tk.Frame(parent, bg=self.BG)
        frame.pack(fill="both", expand=True, pady=5)

        tree = ttk.Treeview(frame, columns=columns, show="headings", height=height)
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=140, anchor="center")

        sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        return tree

    # ───────────── STEP 1 ─────────────
    def step_generate(self):
        self.students_df = generate_student_data()
        self.rooms_df = generate_room_data()
        self.faculty_df = generate_faculty_data()

        self.status.set(f"Data ready: {len(self.students_df)} students, "
                        f"{len(self.rooms_df)} rooms, {len(self.faculty_df)} faculty")

        self.clear(self.tab1)
        f = tk.Frame(self.tab1, bg=self.BG, padx=20, pady=15)
        f.pack(fill="both", expand=True)

        tk.Label(f, text="Data Overview", font=("Arial", 14, "bold"),
                 bg=self.BG, fg=self.ACCENT).pack(anchor="w")
        tk.Label(f, text=f"Students: {len(self.students_df)}  |  "
                        f"Rooms: {len(self.rooms_df)} (capacity {self.rooms_df['Capacity'].sum()})  |  "
                        f"Faculty: {len(self.faculty_df)}",
                 font=("Arial", 10), bg=self.BG, fg="black").pack(anchor="w", pady=(5,10))

        # domain x batch cross tab
        tk.Label(f, text="Student Distribution (Domain x Batch):",
                 font=("Arial", 11, "bold"), bg=self.BG, fg="black").pack(anchor="w")

        cols = ["Domain"] + [f"Batch {b}" for b in BATCHES] + ["Total"]
        tree = self.make_tree(f, cols, height=6)
        tree.column("Domain", width=180, anchor="w")

        ct = self.students_df.groupby(["Domain", "Batch"]).size().unstack(fill_value=0)
        for dom in DOMAINS:
            if dom in ct.index:
                vals = [dom] + [str(ct.loc[dom, b]) if b in ct.columns else "0" for b in BATCHES]
                vals.append(str(sum(int(v) for v in vals[1:])))
                tree.insert("", "end", values=vals)

        # total row
        totals = ["TOTAL"] + [str(len(self.students_df[self.students_df["Batch"]==b])) for b in BATCHES]
        totals.append(str(len(self.students_df)))
        tree.insert("", "end", values=totals)

        self.nb.select(self.tab1)

    # ───────────── STEP 2 ─────────────
    def step_cluster(self):
        if self.students_df is None:
            messagebox.showwarning("Warning", "Pehle data generate karo!")
            return

        self.clustered_df, kmeans, self.n_sessions = perform_clustering(
            self.students_df, self.rooms_df
        )

        n_c = self.clustered_df["Cluster"].nunique()
        self.status.set(f"K-Means done: {n_c} clusters, {self.n_sessions} session(s) needed")

        self.clear(self.tab2)
        f = tk.Frame(self.tab2, bg=self.BG, padx=20, pady=15)
        f.pack(fill="both", expand=True)

        tk.Label(f, text="K-Means Clustering Results", font=("Arial", 14, "bold"),
                 bg=self.BG, fg=self.ACCENT).pack(anchor="w")
        tk.Label(f, text=f"Algorithm: K-Means  |  Clusters: {n_c}  |  "
                        f"Sessions needed: {self.n_sessions}  |  "
                        f"Features: Domain, Batch, GroupIndex (scaled)",
                 font=("Arial", 10), bg=self.BG, fg="black").pack(anchor="w", pady=(5,10))

        cols = ["Cluster", "Size", "Primary Domain", "Batches"]
        tree = self.make_tree(f, cols)
        tree.column("Primary Domain", width=200, anchor="w")

        groups = self.clustered_df.groupby("Cluster")
        for cid in sorted(self.clustered_df["Cluster"].unique()):
            g = groups.get_group(cid)
            dom = g["Domain"].value_counts().index[0]
            bats = ", ".join(map(str, sorted(g["Batch"].unique())))
            tree.insert("", "end", values=(f"Cluster {cid}", len(g), dom, bats))

        self.nb.select(self.tab2)

    # ───────────── STEP 3 ─────────────
    def step_seating(self):
        if self.clustered_df is None:
            messagebox.showwarning("Warning", "Pehle K-Means clustering chalao!")
            return

        self.seating_df = generate_seating_plan(
            self.clustered_df, self.rooms_df, self.n_sessions
        )
        self.status.set(f"Seating plan ready: {len(self.seating_df)} assignments")

        self.clear(self.tab3)
        f = tk.Frame(self.tab3, bg=self.BG, padx=20, pady=15)
        f.pack(fill="both", expand=True)

        tk.Label(f, text="Seating Plan", font=("Arial", 14, "bold"),
                 bg=self.BG, fg=self.ACCENT).pack(anchor="w")

        # filters
        ff = tk.Frame(f, bg=self.BG)
        ff.pack(fill="x", pady=(5, 10))

        tk.Label(ff, text="Session:", font=("Arial", 10), bg=self.BG, fg="black").pack(side="left")
        sessions = ["All"] + sorted(self.seating_df["Session"].unique().tolist())
        self.sess_var = tk.StringVar(value="All")
        ttk.Combobox(ff, textvariable=self.sess_var, values=sessions,
                     width=12, state="readonly").pack(side="left", padx=(5, 15))

        tk.Label(ff, text="Room:", font=("Arial", 10), bg=self.BG, fg="black").pack(side="left")
        rooms = ["All"] + sorted(self.seating_df["RoomName"].unique().tolist())
        self.room_var = tk.StringVar(value="All")
        ttk.Combobox(ff, textvariable=self.room_var, values=rooms,
                     width=12, state="readonly").pack(side="left", padx=5)

        tk.Button(ff, text="Filter", command=self.apply_filter,
                  font=("Arial", 9), bg=self.BTN_BG, fg="white", highlightbackground=self.BTN_BG).pack(side="left", padx=10)

        cols = ["Session", "Room", "Roll No", "Name", "Domain", "Batch", "Cluster"]
        self.seat_tree = self.make_tree(f, cols, height=16)
        self.seat_tree.column("Name", width=160, anchor="w")

        self.fill_seating_tree(self.seating_df)
        self.nb.select(self.tab3)

    def fill_seating_tree(self, data):
        for item in self.seat_tree.get_children():
            self.seat_tree.delete(item)
        for _, r in data.head(500).iterrows():  # pehle 500 dikhao performance ke liye
            self.seat_tree.insert("", "end", values=(
                r["Session"], r["RoomName"], r["RollNumber"],
                r["Name"], r["Domain"], r["Batch"], f"C-{r['Cluster']}"
            ))
        if len(data) > 500:
            self.status.set(f"Showing 500/{len(data)} rows (filter karo specific room dekhne ke liye)")

    def apply_filter(self):
        data = self.seating_df
        if self.sess_var.get() != "All":
            data = data[data["Session"] == self.sess_var.get()]
        if self.room_var.get() != "All":
            data = data[data["RoomName"] == self.room_var.get()]
        self.fill_seating_tree(data)
        self.status.set(f"Filtered: {len(data)} students")

    # ───────────── STEP 4 ─────────────
    def step_faculty(self):
        if self.seating_df is None:
            messagebox.showwarning("Warning", "Pehle seating plan banao!")
            return

        self.faculty_alloc_df = allocate_faculty(self.seating_df, self.faculty_df)
        self.status.set(f"Faculty assigned to {len(self.faculty_alloc_df)} room-sessions")

        self.clear(self.tab4)
        f = tk.Frame(self.tab4, bg=self.BG, padx=20, pady=15)
        f.pack(fill="both", expand=True)

        tk.Label(f, text="Faculty Allocation", font=("Arial", 14, "bold"),
                 bg=self.BG, fg=self.ACCENT).pack(anchor="w")
        tk.Label(f, text="Faculty assigned based on dominant domain in each room",
                 font=("Arial", 10), bg=self.BG, fg="black").pack(anchor="w", pady=(5,10))

        cols = ["Session", "Room", "Faculty", "Faculty Domain", "Students", "Domains", "Batches"]
        tree = self.make_tree(f, cols)
        tree.column("Faculty", width=180, anchor="w")
        tree.column("Domains", width=200, anchor="w")

        for _, r in self.faculty_alloc_df.iterrows():
            tree.insert("", "end", values=(
                r["Session"], r["RoomName"], r["FacultyName"],
                r["FacultyDomain"], r["StudentCount"],
                r["DomainsInRoom"], r["BatchesInRoom"]
            ))

        self.nb.select(self.tab4)

    # ───────────── STEP 5 ─────────────
    def step_report(self):
        if self.students_df is None:
            messagebox.showwarning("Warning", "Pehle data generate karo!")
            return

        self.clear(self.tab5)
        f = tk.Frame(self.tab5, bg=self.BG, padx=20, pady=15)
        f.pack(fill="both", expand=True)

        tk.Label(f, text="Exam Management Report", font=("Arial", 14, "bold"),
                 bg=self.BG, fg=self.ACCENT).pack(anchor="w", pady=(0,10))

        report = generate_report(
            self.students_df, self.seating_df, self.faculty_alloc_df, self.rooms_df
        )

        txt = tk.Text(f, font=("Courier New", 10), wrap="word", bg="#FFFFF8", fg="black", bd=1, relief="solid", insertbackground="black")
        txt.insert("1.0", report)
        txt.config(state="disabled")
        sb = ttk.Scrollbar(f, orient="vertical", command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        txt.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        self.nb.select(self.tab5)
        self.status.set("Report generated")

    # ───────────── EXPORT ─────────────
    def export_csv(self):
        if self.seating_df is None and self.students_df is None:
            messagebox.showwarning("Warning", "Kuch data generate karo pehle!")
            return

        folder = filedialog.askdirectory(title="Folder select karo")
        if not folder:
            return

        saved = []
        if self.students_df is not None:
            self.students_df.to_csv(os.path.join(folder, "students.csv"), index=False)
            saved.append("students.csv")
        if self.seating_df is not None:
            self.seating_df.to_csv(os.path.join(folder, "seating_plan.csv"), index=False)
            saved.append("seating_plan.csv")
        if self.faculty_alloc_df is not None:
            self.faculty_alloc_df.to_csv(os.path.join(folder, "faculty_allocation.csv"), index=False)
            saved.append("faculty_allocation.csv")

        messagebox.showinfo("Done", f"Saved: {', '.join(saved)}\nFolder: {folder}")
        self.status.set(f"Exported to {folder}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    root = tk.Tk()
    app = ExamManagementGUI(root)
    root.mainloop()
