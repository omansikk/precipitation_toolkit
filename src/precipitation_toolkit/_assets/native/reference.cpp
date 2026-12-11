#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double omega = 0.09236 / 3890.;
constexpr double volume_factor = pi / 6 * 1e-18; // diameters in micrometres
constexpr std::array<double,3> x{.8,.1,.1};
using Moments = std::array<double,5>;
constexpr int choose[5][5] = {{1},{1,1},{1,2,1},{1,3,3,1},{1,4,6,4,1}};

bool valid(double z) { return std::isfinite(z) && z >= 0; }

Moments translate(const Moments& old, double shift, double birth, double ell) {
    // Characteristic solution for frozen uniform diameter velocity and birth rate.
    Moments ds{1}, ls{1}, result{};
    for (int j=1; j<5; ++j) {
        ds[j] = ds[j-1]*shift;
        ls[j] = ls[j-1]*ell;
    }

    for (int j=0; j<5; ++j)
        for (int i=0; i<=j; ++i)
            result[j] += choose[j][i]*ds[i]*(old[j-i] + birth*ls[j-i]/(i+1));
    return result;
}

double demand(const Moments& old, double shift, double birth, double ell) {
    // Positive expansion avoids subtracting two nearly equal solid moments.
    return volume_factor / omega *
        (shift*(3*old[2]+shift*(3*old[1]+shift*old[0])) +
         birth*(ell*ell*ell+shift*(1.5*ell*ell+shift*(ell+.25*shift))));
}
}

extern "C" void characteristic(const double* old, double shift, double born,
                                double diameter, double survival, double* out) {
    // Prescribed uniform births; survival here applies to the incoming population.
    Moments mom{};
    for (int j=0; j<5; ++j) mom[j] = survival*old[j];
    const auto updated = translate(mom,shift,born,diameter);
    std::copy(updated.begin(), updated.end(), out);
}

// Status codes are mirrored by forward.py. Each call spans a complete schedule.
extern "C" int integrate(
    int n, int ne, int reduced, const double* piv, const double* spacing,
    const double* shape, const double* event, const double* initial,
    const double* p, double* populations, double* rows, double* audit) {
    const double kb=p[0], kg=p[1], ell=p[2]*1e6, amplification=p[3], beta=p[4];
    const double dt_max=p[5], c_ref=p[6], a_ref=p[7], birth_volume=p[8], ghost=p[9];
    const double ghost43=std::pow(ghost,4./3);
    const int bin_count = reduced ? 0 : n;
    std::vector<double> counts(bin_count), jumps(bin_count), moves(bin_count);
    int left=0, right=-1, bl=0;
    double bh=0;
    if (birth_volume < piv[0] || birth_volume > piv[n-1]) return 2;
    if (!reduced) {
        bl=std::max(1,int(std::lower_bound(piv,piv+n,birth_volume)-piv))-1;
        bh=(birth_volume-piv[bl])/(piv[bl+1]-piv[bl]);
    }

    Moments moments{};
    std::array<double,8> z{}, added{}, exported{};
    std::copy(initial,initial+8,z.begin());
    std::array<double,3> escape{};
    const auto solid = [&]() {
        if (reduced) return volume_factor*moments[3];
        double sum=0;
        for (int i=left; i<=right; ++i) sum += counts[i]*piv[i];
        return sum;
    };

    const auto pool = [&]() {return std::min({z[0]/x[0],z[1]/x[1],z[2]/x[2]});};
    const auto tail = [&](double retained, int k) {
        return escape[k] == 0 ? 0. : escape[k]/(escape[k]+retained);
    };

    const auto check = [&]() {
        const double s=solid();
        if (!valid(s) || z[6]<=0 || !std::all_of(z.begin(),z.end(),valid)
                || !std::all_of(escape.begin(),escape.end(),valid)) return 3;
        for (int j=0;j<8;++j) {
            double residual=z[j]+exported[j]-added[j]-initial[j];
            if (j<3) residual+=x[j]*(s+escape[1])/omega;
            const double tolerance=j==6 ? 1e-12 : 1e-9;
            if (!std::isfinite(residual) || std::abs(residual)>tolerance) return 4;
            audit[j]=std::max(audit[j],std::abs(residual));
        }

        return 0;
    };

    double time=0, min_pool=std::numeric_limits<double>::infinity(), min_scale=1;
    int steps=0, capped=0, stopped=0;
    for (int e=0; e<ne; ++e) {
        const double* row=event+11*e;
        const double target=row[0], sample=row[1];
        const int report=int(row[2]);
        const double* feed=row+3;
        const auto start_state=z;
        const double elapsed=target-time, start=time;
        int local_steps=0;
        while (time<target) {
            if (++local_steps>1000000) return 5;
            const double ammonia=start_state[5]+feed[5]*(time-start);
            const double driver=pool()/z[6]/c_ref*amplification*
                std::exp(-beta*(ammonia/z[6]-a_ref)/a_ref);
            const double g=kg*driver;
            const double birth_driver=(p[10]==1. && p[11]==0.) ? driver :
                pool()/z[6]/c_ref*(amplification*p[10])*
                std::exp(-(beta+p[11])*(ammonia/z[6]-a_ref)/a_ref);
            const double j=kb*birth_driver;
            if (!valid(driver) || !valid(g) || !valid(j)) return 3;
            const double remaining=target-time;
            double dt=std::min(dt_max,remaining);
            const double s=solid();
            if (!reduced) {
                double max_jump=0;
                for (int i=left;i<=right;++i) {
                    jumps[i]=counts[i]>0 ? shape[i]*g/spacing[i] : 0.;
                    if (!valid(jumps[i])) return 3;
                    max_jump=std::max(max_jump,jumps[i]);
                }

                if (max_jump>0) dt=std::min(dt,std::nextafter(.8/max_jump,0.));
            }

            if (!(time+dt>time)) return 5;
            for (int i=0;i<8;++i) z[i]+=feed[i]*dt;
            // Compute passive feed analytically from the last checkpoint.
            for (int i=3;i<6;++i) z[i]=start_state[i]+feed[i]*(time-start+dt);
            const double birth=(z[6]+s)*j*dt;
            const double shift=g*dt*1e6;
            if (!valid(birth) || !valid(shift) || !std::all_of(z.begin(),z.end(),valid)) return 3;
            double scale=1, needed;
            const double available=pool();
            if (reduced) {
                needed=demand(moments,shift,birth,ell);
                if (!valid(needed)) return 3;
                if (needed*x[0]>z[0] || needed*x[1]>z[1] || needed*x[2]>z[2]) {
                    const double linear=volume_factor/omega * (3*shift*moments[2]+birth*ell*ell*ell);
                    double low=0, high=1;
                    // Bound the root using only the two linear terms. When their
                    // sum overflows there is already an invalid demand above.
                    if (linear>0 && available<linear)
                        high=std::nextafter(available/linear,1.);
                    // Growth and birth yield a positive polynomial of scale. Use a
                    // full bracket since higher-order terms shrink faster than scale.
                    for (int i=0;i<64;++i) {
                        const double mid=(low+high)*.5;
                        const double trial=demand(moments,mid*shift,mid*birth,ell);
                        if (trial*x[0]<=z[0] && trial*x[1]<=z[1] && trial*x[2]<=z[2])
                            low=mid;
                        else high=mid;
                    }

                    scale=low;
                }

                needed=demand(moments,scale*shift,scale*birth,ell);
            } else {
                double vol=0;
                for (int i=left;i<=right;++i) {
                    moves[i]=counts[i]*(jumps[i]*dt);
                    vol+=moves[i]*spacing[i];
                }

                needed=(vol+birth*birth_volume)/omega;
                if (!valid(needed)) return 3;
                if (needed>available) scale=std::nextafter(available/needed,0.);
                needed*=scale;
            }

            if (needed*x[0]>z[0] || needed*x[1]>z[1] || needed*x[2]>z[2]) {
                scale=std::nextafter(scale,0.);
                if (reduced) needed=demand(moments,scale*shift,scale*birth,ell);
                else {
                    double vol=0;
                    for (int i=left;i<=right;++i) vol+=moves[i]*spacing[i];
                    needed=((vol+birth*birth_volume)/omega)*scale;
                }
            }

            if (needed>0 && scale>0) {
                if (reduced) {
                    moments=translate(moments,scale*shift,scale*birth,ell);
                    if (!std::all_of(moments.begin(),moments.end(),valid)) return 3;
                } else {
                    const double escaped=right==n-1 ? moves[right]*scale : 0.;
                    const int old_right=right;
                    for (int i=left;i<=old_right;++i)
                        counts[i]*=1-(jumps[i]*dt)*scale;
                    if (birth>0) {
                        const double born=birth*scale;
                        counts[bl]+=born*(1-bh);
                        counts[bl+1]+=born*bh;
                    }

                    for (int i=left;i<=old_right && i<n-1;++i) counts[i+1]+=moves[i]*scale;
                    if (old_right>=0 && old_right<n-1 && counts[old_right+1]>0) ++right;
                    if (birth>0) {
                        if (old_right<0) left=bl;
                        right=std::max(right,bl+1);
                    }

                    for (int i=left;i<=right;++i) if (!valid(counts[i])) return 3;
                    escape[0]+=escaped;
                    escape[1]+=escaped*ghost;
                    escape[2]+=escaped*ghost43;
                    if (escaped>0) {
                        double count=0, m43=0;
                        for (int i=left;i<=right;++i) {
                            count+=counts[i];
                            m43+=counts[i]*std::pow(piv[i],4./3);
                        }

                        if (tail(count,0)>1e-10 || tail(solid(),1)>1e-10 || tail(m43,2)>1e-10)
                            return 2;
                    }
                }

                for (int i=0;i<3;++i) {
                    z[i]-=needed*x[i];
                    if (!valid(z[i])) return 3;
                }
            }

            ++steps;
            capped+=scale>0 && scale<1;
            stopped+=scale==0;
            min_scale=std::min(min_scale,scale);
            time=dt>=remaining ? target : time+dt;
        }

        for (int i=0;i<8;++i) added[i]+=feed[i]*elapsed;
        if (const int failure=check()) return failure;
        if (time>0) min_pool=std::min(min_pool,pool());
        if (report>=0) {
            double* out=rows+14*report;
            out[0]=time; out[1]=pool(); out[2]=z[6]; out[3]=z[7];
            out[4]=escape[0]; out[5]=escape[1]; out[6]=escape[2];
            std::copy(z.begin(),z.begin()+6,out+7);
            out[13]=solid();
            if (reduced) std::copy(moments.begin(),moments.end(),populations+report*5);
            else std::copy(counts.begin(),counts.end(),populations+report*n);
        }

        if (sample>0) {
            const double s=solid(), f=sample/(z[6]+s);
            if (!(f>=0 && f<1)) return 6;
            for (int i=0;i<8;++i) {
                exported[i]+=z[i]*f;
                z[i]*=1-f;
            }

            for (int i=0;i<3;++i) exported[i]+=x[i]*(s*f/omega);
            if (reduced) for (double& m:moments) m*=1-f;
            else for (int i=left;i<=right;++i) counts[i]*=1-f;
            if (const int failure=check()) return failure;
        }
    }

    audit[8]=steps; audit[9]=capped; audit[10]=stopped;
    audit[11]=min_scale; audit[12]=min_pool;
    return 0;
}
