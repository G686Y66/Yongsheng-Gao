// Exact integer-weight STDP training and two-output LIF inference.
// Matches the supplied core's update order and truncation; no fast-math.
#include <algorithm>
#include <cstdint>
#include <vector>

static void voltage(const int64_t* data, const int64_t* weights,
                    const double* current, double decay, int cols, int steps,
                    double* v) {
  for (int row=0; row<2; ++row) {
    double pre=0.;
    for (int t=0; t<steps; ++t) {
      pre=pre*decay+current[weights[row*cols+data[t]]/8];
      v[row*steps+t]=pre;
    }
  }
}

static void prediction(const double* v, double vth, int steps,
                       int64_t& pred, int64_t& decision) {
  for (int t=0; t<steps; ++t) {
    bool c0=v[t]>=vth, c1=v[steps+t]>=vth;
    if (c0 || c1) {
      pred=(c1 && (!c0 || v[steps+t]>v[t])) ? 1 : 0;
      decision=t; return;
    }
  }
  double maximum=0.; pred=0; decision=steps;
  for (int t=0; t<steps; ++t)
    for (int row=0; row<2; ++row)
      if (v[row*steps+t]>maximum) {
        maximum=v[row*steps+t]; pred=row;
      }
}

extern "C" void train_fixed(
    const int64_t* x, const int64_t* y, int samples, int steps,
    int64_t* weights, int cols, const int64_t* target,
    const double* suppress, const double* current, double decay,
    double vth, double lr, int step, int epochs) {
  std::vector<int64_t> changes(2*cols);
  std::vector<double> v(2*steps);
  for (int epoch=0; epoch<epochs; ++epoch) {
    std::fill(changes.begin(),changes.end(),0);
    for (int sid=0; sid<samples; ++sid) {
      const int64_t* data=x+sid*steps;
      voltage(data,weights,current,decay,cols,steps,v.data());
      const int label=static_cast<int>(y[sid]);
      int target_first=steps;
      for (int t=0; t<steps; ++t)
        if (v[label*steps+t]>=vth) {target_first=t;break;}
      for (int row=0; row<2; ++row) {
        if (row==label) {
          for (int t=0; t<steps; ++t)
            changes[row*cols+data[t]]+=target[target_first*steps+t];
        } else {
          for (int t=0; t<target_first; ++t) {
            if (v[row*steps+t]>=vth) {
              for (int back=t; back>0; --back) {
                if (v[row*steps+back-1]<v[row*steps+back]) {
                  auto index=row*cols+data[back];
                  changes[index]=static_cast<int64_t>(
                    static_cast<double>(changes[index])+suppress[t*steps+back]);
                } else break;
              }
              break;
            }
          }
        }
      }
    }
    for (int row=0; row<2; ++row)
      for (int col=0; col<cols; ++col) {
        const int i=row*cols+col;
        double delta=std::max(-double(step),std::min(
            double(changes[i])/(lr*samples),double(step)));
        weights[i]=std::max(int64_t(0),std::min(
            static_cast<int64_t>(double(weights[i])+delta),int64_t(255)));
      }
  }
}

extern "C" void infer(
    const int64_t* x, int samples, int steps, const int64_t* weights,
    int cols, const double* current, double decay, double vth,
    int64_t* pred, int64_t* decision, double* score) {
  std::vector<double> v(2*steps);
  for (int sid=0; sid<samples; ++sid) {
    voltage(x+sid*steps,weights,current,decay,cols,steps,v.data());
    prediction(v.data(),vth,steps,pred[sid],decision[sid]);
    double a=v[steps], n=v[0];
    for (int t=1; t<steps; ++t) {
      a=std::max(a,v[steps+t]);n=std::max(n,v[t]);
    }
    score[sid]=a-n;
  }
}
