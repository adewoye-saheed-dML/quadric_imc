
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <string>
#include <vector>
#include <iostream>

using namespace std;

// ─── Tiny 3D / 4D math ───────────────────────────────────────────────────────

struct Vec3 {
    double x, y, z;
    Vec3() : x(0), y(0), z(0) {}
    Vec3(double x, double y, double z) : x(x), y(y), z(z) {}
    Vec3 operator+(const Vec3& o) const { return {x+o.x, y+o.y, z+o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x-o.x, y-o.y, z-o.z}; }
    Vec3 operator*(double s)       const { return {x*s,   y*s,   z*s  }; }
    double dot(const Vec3& o) const { return x*o.x + y*o.y + z*o.z; }
    Vec3 cross(const Vec3& o) const {
        return {y*o.z - z*o.y, z*o.x - x*o.z, x*o.y - y*o.x};
    }
    double norm2() const { return x*x + y*y + z*z; }
    double norm()  const { return sqrt(norm2()); }
    Vec3 normalized() const { double n=norm(); return (n>1e-14)?(*this)*(1.0/n):*this; }
    Vec3 cwiseMin(const Vec3& o) const { return {min(x,o.x),min(y,o.y),min(z,o.z)}; }
    Vec3 cwiseMax(const Vec3& o) const { return {max(x,o.x),max(y,o.y),max(z,o.z)}; }
};

struct Q4 {
    double c[10]; 
    Q4() { memset(c, 0, sizeof(c)); }
    inline double get(int r, int c_) const {
        if (r > c_) swap(r, c_);
        static const int idx[4][4]={{0,1,2,3},{1,4,5,6},{2,5,7,8},{3,6,8,9}};
        return c[idx[r][c_]];
    }
    Q4& operator+=(const Q4& o) {
        for (int i=0;i<10;++i) c[i]+=o.c[i];
        return *this;
    }
    Q4 operator+(const Q4& o) const { Q4 r=*this; r+=o; return r; }

    double eval(double x, double y, double z) const {
        double v[4] = {x, y, z, 1.0};
        double s = 0;
        for (int i=0;i<4;++i)
            for (int j=0;j<4;++j)
                s += v[i]*get(i,j)*v[j];
        return s;
    }
};

static Q4 make_plane_quadric(double a, double b, double c, double d) {
    double p[4] = {a, b, c, d};
    Q4 q;
    int k = 0;
    for (int i=0;i<4;++i)
        for (int j=i;j<4;++j)
            q.c[k++] = p[i]*p[j];
    return q;
}

// ─── Mesh data structures & Fast Markers ─────────────────────────────────────

static int NV, NF;
static vector<Vec3>  vpos;
static vector<Q4>    vQ;
static vector<bool>  vdead;
static vector<array<int,3>> faces;
static vector<bool>          fdead;
static vector<vector<int>>   vadj; 
static int nv_alive, nf_alive;

static vector<int> v_marker;
static int current_v_marker = 0;
static vector<int> f_marker;
static int current_f_marker = 0;

static void remove_adj(int vertex, int face_idx) {
    auto& adj = vadj[vertex];
    for (size_t i = 0; i < adj.size(); ++i) {
        if (adj[i] == face_idx) {
            adj[i] = adj.back(); 
            adj.pop_back();      
            break;
        }
    }
}

static Vec3 face_normal_unnormalized(int fi) {
    auto& f = faces[fi];
    return (vpos[f[1]] - vpos[f[0]]).cross(vpos[f[2]] - vpos[f[0]]);
}
static Vec3 face_normal(int fi) {
    return face_normal_unnormalized(fi).normalized();
}

// ─── I/O ─────────────────────────────────────────────────────────────────────

static vector<char> slurp_stdin() {
    vector<char> buf;
    buf.reserve(1 << 27);
    char chunk[1 << 16];
    size_t n;
    while ((n = fread(chunk, 1, sizeof(chunk), stdin)) > 0)
        buf.insert(buf.end(), chunk, chunk + n);
    buf.push_back('\0');
    return buf;
}

static void load_obj() {
    vector<char> raw = slurp_stdin();
    char* p = raw.data();
    NV = (int)strtol(p, &p, 10);
    NF = (int)strtol(p, &p, 10);

    vpos.resize(NV);
    vQ.resize(NV);
    vdead.resize(NV, false);
    faces.resize(NF);
    fdead.resize(NF, false);
    vadj.resize(NV);
    
    v_marker.assign(NV, 0);
    f_marker.assign(NF, 0);

    nv_alive = NV;
    nf_alive = NF;

    for (int i = 0; i < NV; ++i) {
        while (*p==' '||*p=='\n'||*p=='\r'||*p=='\t') ++p;
        ++p; 
        double x = strtod(p,&p), y = strtod(p,&p), z = strtod(p,&p);
        vpos[i] = {x, y, z};
    }
    for (int i = 0; i < NF; ++i) {
        while (*p==' '||*p=='\n'||*p=='\r'||*p=='\t') ++p;
        ++p; 
        int a=(int)strtol(p,&p,10)-1;
        int b=(int)strtol(p,&p,10)-1;
        int c=(int)strtol(p,&p,10)-1;
        faces[i] = {a, b, c};
        vadj[a].push_back(i); 
        vadj[b].push_back(i); 
        vadj[c].push_back(i);
    }
}

static void save_obj() {
    vector<int> remap(NV, -1);
    string out;
    out.reserve((size_t)nv_alive*40 + (size_t)nf_alive*24 + 32);
    char line[128];
    out.append(line, snprintf(line, sizeof line, "%d %d\n", nv_alive, nf_alive));
    int idx = 0;
    for (int i = 0; i < NV; ++i) {
        if (vdead[i]) continue;
        remap[i] = idx++;
        out.append(line, snprintf(line, sizeof line,
            "v %.10g %.10g %.10g\n", vpos[i].x, vpos[i].y, vpos[i].z));
    }
    for (int i = 0; i < NF; ++i) {
        if (fdead[i]) continue;
        auto& f = faces[i];
        out.append(line, snprintf(line, sizeof line, "f %d %d %d\n",
            remap[f[0]]+1, remap[f[1]]+1, remap[f[2]]+1));
    }
    fwrite(out.data(), 1, out.size(), stdout);
}

// ─── Build initial quadrics ───────────────────────────────────────────────────

static void build_quadrics() {
    for (int fi = 0; fi < NF; ++fi) {
        auto& f = faces[fi];
        Vec3 p0=vpos[f[0]], p1=vpos[f[1]], p2=vpos[f[2]];
        Vec3 n = (p1-p0).cross(p2-p0);
        double len = n.norm();
        if (len < 1e-14) continue;
        n = n * (1.0/len);
        double d = -(n.x*p0.x + n.y*p0.y + n.z*p0.z);
        
        Q4 Kp = make_plane_quadric(n.x, n.y, n.z, d);
        // Pure geometric QEM (no area weighting)
        vQ[f[0]] += Kp;
        vQ[f[1]] += Kp;
        vQ[f[2]] += Kp;
    }
}

// ─── Optimal collapse position (Standard 3x3 QEM) ─────────────────────────────

Vec3 optimal_position(const Q4& Q, int vk, int vr) {
    double A[3][3] = {
        {Q.get(0,0), Q.get(0,1), Q.get(0,2)},
        {Q.get(1,0), Q.get(1,1), Q.get(1,2)},
        {Q.get(2,0), Q.get(2,1), Q.get(2,2)}
    };

    double b[3] = {
        -Q.get(0,3),
        -Q.get(1,3),
        -Q.get(2,3)
    };

    auto det3 = [](double m[3][3]) -> double {
        return
            m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) -
            m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) +
            m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]);
    };

    double detA = det3(A);

    if (fabs(detA) > 1e-12) {
        auto solve_col = [&](int col) {
            double M[3][3];
            for (int r=0;r<3;r++)
                for (int c=0;c<3;c++)
                    M[r][c] = (c==col ? b[r] : A[r][c]);
            return det3(M)/detA;
        };

        return {
            solve_col(0),
            solve_col(1),
            solve_col(2)
        };
    }

    Vec3 v1 = vpos[vk];
    Vec3 v2 = vpos[vr];
    Vec3 mid = (v1 + v2) * 0.5;

    double c1 = Q.eval(v1.x,v1.y,v1.z);
    double c2 = Q.eval(v2.x,v2.y,v2.z);
    double cm = Q.eval(mid.x,mid.y,mid.z);

    if (c1 <= c2 && c1 <= cm) return v1;
    if (c2 <= c1 && c2 <= cm) return v2;

    return mid;
}

// ─── Manifold safety (O(1) lookups) ───────────────────────────────────────────

static bool collapse_is_safe(int vk, int vr, const Vec3& np) {
    current_f_marker++;
    vector<int> shared;
    for (int fi : vadj[vr]) f_marker[fi] = current_f_marker;
    for (int fi : vadj[vk]) {
        if (f_marker[fi] == current_f_marker) shared.push_back(fi);
    }

    current_v_marker++;
    int common = 0;
    for (int fi : vadj[vr]) {
        for (int k = 0; k < 3; ++k) {
            int v = faces[fi][k];
            if (v != vr && v_marker[v] != current_v_marker) {
                v_marker[v] = current_v_marker;
            }
        }
    }
    for (int fi : vadj[vk]) {
        for (int k = 0; k < 3; ++k) {
            int v = faces[fi][k];
            if (v != vk && v_marker[v] == current_v_marker) {
                common++;
                v_marker[v] = current_v_marker + 1; // Mark to prevent double count
            }
        }
    }

    if (common != (int)shared.size()) return false;

    // Normal flip check
    for (int vi : {vk, vr}) {
        for (int fi : vadj[vi]) {
            if (f_marker[fi] == current_f_marker) continue; // Skip shared
            auto& f = faces[fi];
            Vec3 pts[3];
            for (int k=0;k<3;++k)
                pts[k] = (f[k]==vk||f[k]==vr) ? np : vpos[f[k]];
            Vec3 old_n = (vpos[f[1]]-vpos[f[0]]).cross(vpos[f[2]]-vpos[f[0]]);
            Vec3 new_n = (pts[1]-pts[0]).cross(pts[2]-pts[0]);
            if (new_n.norm2() < 1e-20) return false;   
            if (old_n.dot(new_n) <= 0.0) return false; 
        }
    }
    return true;
}

// ─── Edge collapse ────────────────────────────────────────────────────────────

static void do_collapse(int vk, int vr, const Vec3& np) {
    vpos[vk] = np;
    vQ[vk]  += vQ[vr];

    current_f_marker++;
    vector<int> shared;
    for (int fi : vadj[vr]) f_marker[fi] = current_f_marker;
    for (int fi : vadj[vk]) {
        if (f_marker[fi] == current_f_marker) shared.push_back(fi);
    }

    for (int fi : shared) {
        for (int k=0;k<3;++k) remove_adj(faces[fi][k], fi);
        fdead[fi] = true;
        --nf_alive;
    }
    
    current_f_marker++;
    for (int fi : vadj[vk]) f_marker[fi] = current_f_marker;
    
    for (int fi : vadj[vr]) {
        for (int k=0;k<3;++k) {
            if (faces[fi][k] == vr) faces[fi][k] = vk;
        }
        if (f_marker[fi] != current_f_marker) {
            vadj[vk].push_back(fi);
        }
    }
    vadj[vr].clear();
    vdead[vr] = true;
    --nv_alive;
}

// ─── Priority queue ───────────────────────────────────────────────────────────

struct Cand {
    double pq_cost;
    double raw_cost;
    int vk, vr, ts; 
    Vec3 vbar;
};
struct CmpCand {
    bool operator()(const Cand& a, const Cand& b) const { return a.pq_cost > b.pq_cost; }
};

static vector<int> vts; 
static priority_queue<Cand, vector<Cand>, CmpCand> pq;

static Cand make_cand(int vk, int vr) {
    Q4 Q = vQ[vk] + vQ[vr];
    Vec3 vbar = optimal_position(Q, vk, vr);
    
    double raw_cost = Q.eval(vbar.x, vbar.y, vbar.z);
    if (raw_cost < 0) raw_cost = 0;

    double penalty = 1.0;
    
    current_f_marker++;
    vector<int> shared_faces;
    for (int f1 : vadj[vr]) f_marker[f1] = current_f_marker;
    for (int f1 : vadj[vk]) {
        if (f_marker[f1] == current_f_marker) shared_faces.push_back(f1);
    }

    // Perceptual Penalties
    if (shared_faces.size() == 2) {
        Vec3 n1 = face_normal(shared_faces[0]);
        Vec3 n2 = face_normal(shared_faces[1]);
        
        double d = n1.dot(n2);
        penalty += max(0.0, 1.0 - d) * 5.0; 

        if ((n1.x * n2.x < 0) || (n1.y * n2.y < 0) || (n1.z * n2.z < 0)) {
            penalty *= 20.0; 
        }
    } else if (shared_faces.size() > 2) {
        penalty *= 50.0; 
    }

    double pq_cost = raw_cost * penalty;
    return {pq_cost, raw_cost, vk, vr, vts[vk]+vts[vr], vbar};
}

static void push_edges_of(int v) {
    current_v_marker++;
    vector<int> nbrs;
    for (int fi : vadj[v]) {
        for (int k=0;k<3;++k) {
            int u = faces[fi][k];
            if (u != v && v_marker[u] != current_v_marker) {
                v_marker[u] = current_v_marker;
                nbrs.push_back(u);
            }
        }
    }
    for (int u : nbrs) {
        pq.push(make_cand(v, u));
        pq.push(make_cand(u, v));
    }
}

// ─── Hausdorff budget ────────────────────────────────────────────────────────

static double cost_ceiling() {
    Vec3 mn=vpos[0], mx=vpos[0];
    for (int i=0;i<NV;++i) {
        mn=mn.cwiseMin(vpos[i]);
        mx=mx.cwiseMax(vpos[i]);
    }
    Vec3 d = mx - mn;
    double diag = sqrt(d.x*d.x + d.y*d.y + d.z*d.z);
    
    // Strict 5% Hausdorff tolerance.
    double tol = 0.05 * 0.75 * diag; 
    return tol * tol;
}

// ─── Main ────────────────────────────────────────────────────────────────────

static void simplify() {
    build_quadrics();
    vts.assign(NV, 0);

    for (int fi = 0; fi < NF; ++fi) {
        auto& f = faces[fi];
        for (int k=0;k<3;++k)
            pq.push(make_cand(f[k], f[(k+1)%3]));
    }

    double ceiling = cost_ceiling();

    while (!pq.empty()) {
        Cand cand = pq.top(); pq.pop();
        int vk=cand.vk, vr=cand.vr;

        if (nv_alive <= 4) break;
        if (vdead[vk] || vdead[vr]) continue;
        if (cand.ts != vts[vk]+vts[vr]) continue; 
        
        if (vadj[vk].size() + vadj[vr].size() > 60) continue;
        
    
        if (cand.raw_cost > ceiling) continue;            

        
        double moveDistK = (cand.vbar - vpos[vk]).norm();
        double moveDistR = (cand.vbar - vpos[vr]).norm();
        if (moveDistK > 0.01 || moveDistR > 0.01) continue;

        if (!collapse_is_safe(vk, vr, cand.vbar)) continue;

        do_collapse(vk, vr, cand.vbar);
        vts[vk]++;
        push_edges_of(vk);
    }
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(NULL);

    load_obj();
    simplify();
    save_obj();
    return 0;
}