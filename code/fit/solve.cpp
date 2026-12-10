// Homophonic substitution with nulls: simulated annealing on a generative likelihood. Nulls are allowed in the last 45% of a run.
// score = LM log-prob of the letters + sum_s n_s log(n_s/n_class) + null/letter choice term
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <string>
#include <algorithm>
using namespace std;
static vector<float> T[6]; static int P26[7];
static void load(const char*b){P26[0]=1;for(int i=1;i<7;i++)P26[i]=P26[i-1]*26;for(int n=1;n<=5;n++){T[n].resize(P26[n]);string f=string(b)+"."+to_string(n);FILE*h=fopen(f.c_str(),"rb");if(!h||fread(T[n].data(),4,P26[n],h)!=(size_t)P26[n]){fprintf(stderr,"lm %s\n",f.c_str());exit(1);}fclose(h);}}
static vector<int> S; static int K; static vector<int> cnt; static bool allow_null;
static double score(const vector<int>&m){
  double L=0;int ctx=0,len=0;
  for(int s:S){ if(s<0){ctx=0;len=0;continue;} int c=m[s]; if(c==26)continue;
    L+=T[len+1][ctx*26+c]; if(len<4){ctx=ctx*26+c;len++;}else ctx=(ctx%P26[3])*26+c; }
  double nc[27]={0},N=0; for(int k=0;k<K;k++){nc[m[k]]+=cnt[k];N+=cnt[k];}
  for(int k=0;k<K;k++)if(cnt[k])L+=cnt[k]*log(cnt[k]/nc[m[k]]);
  double n0=nc[26],n1=N-n0; if(n0>0)L+=n0*log(n0/N); if(n1>0)L+=n1*log(n1/N);
  return L;}
int main(int c,char**v){ // lm seq K restarts iters seed null
  load(v[1]);FILE*h=fopen(v[2],"r");int x;while(fscanf(h,"%d",&x)==1)S.push_back(x);fclose(h);
  K=atoi(v[3]);int R=atoi(v[4]);long I=atol(v[5]);mt19937 g(atoi(v[6]));allow_null=atoi(v[7]);
  cnt.assign(K,0);for(int s:S)if(s>=0)cnt[s]++;
  vector<int> act;for(int k=0;k<K;k++)if(cnt[k])act.push_back(k);
  vector<double> uni(26);for(int i=0;i<26;i++)uni[i]=exp(T[1][i]);discrete_distribution<int> U(uni.begin(),uni.end());
  uniform_real_distribution<double> u(0,1);
  for(int r=0;r<R;r++){vector<int> m(K,4);for(int k:act)m[k]=U(g);double cur=score(m),best=cur;auto bm=m;
    for(long i=0;i<I;i++){double t=12.0*pow(0.25/12.0,(double)i/I);auto o=m;
      int a=act[g()%act.size()];
      if(u(g)<0.45){int b=act[g()%act.size()];swap(m[a],m[b]);if(m==o)continue;}
      else {int n=(allow_null&&i>I*0.55&&u(g)<0.15)?26:(u(g)<0.5?U(g):(int)(g()%26));if(n==m[a])continue;m[a]=n;}
      double s=score(m);if(s>=cur||u(g)<exp((s-cur)/t)){cur=s;if(s>best){best=s;bm=m;}}else m=o;}
    printf("%.2f",best);for(int k=0;k<K;k++)printf(" %d",cnt[k]?bm[k]:-1);printf("\n");fflush(stdout);}
}
