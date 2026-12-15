import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm

def heatmap(x,y,z,clim=None,cmap=None,title="",plot_float=False,
            xlabel=None,ylabel=None,figsize=(8,6),cax_title=None):

    if cmap is None:
        cmap = cm.get_cmap('viridis')
    fig,axx = plt.subplots(1,1,figsize=figsize)
    if clim is not None:
        pcm = axx.pcolor(z,cmap=cmap,vmin=clim[0],vmax=clim[1])
    else:
        pcm = axx.pcolor(z, cmap=cmap)
    cbar = plt.colorbar(pcm,ax=axx)
    axx.set_yticks(np.arange(len(y))+0.5)
    axx.set_xticks(np.arange(len(x))+0.5)
    axx.set_yticklabels(y)
    axx.set_xticklabels(x)
    for j in range(len(y)):
        for k in range(len(x)):
            if plot_float:
                text = axx.text(k+0.5, j+0.5, "%4.2f"%z[j, k],
                                   ha="center", va="center", color="r")
            else:
                text = axx.text(k+0.5, j+0.5, "%i"%np.round(z[j, k]),
                                   ha="center", va="center", color="r")
    if cax_title is not None:
        text = fig.text(0.92, 0.93, cax_title,ha="center", va="center", color="k")

    axx.set_xlabel(xlabel)
    axx.set_ylabel(ylabel)
    fig.suptitle(title)

    #axx[5].axis('off')
    #plt.savefig(os.path.join(pth,'%s_%s_%s_harv_test_q90.png'%(f_or_c,varc,spp)),dpi=400,bbox_inches="tight")
    #plt.show()

    return fig,axx

def run_plot_CO2_test(show=False,wind=4.0,dic = 3000., alk = 1500.,days=30, dilution=0.10):

    #schmidt_cases = [0,1,2]
    #piston_cases = [1,2,3,4,5,6,7]
    schmidt_cases = [2]
    piston_cases = [4,6,7]

    title = 'Wind: %d | DIC: %d | Alk: %d | Days: %i | Dilution: %g'%(wind,dic,alk,days,dilution)
    save_str = '-%d-%d-%d-%idays-%g'%(wind,dic,alk,days,dilution)
    save_str = save_str.replace('.','_')

    os.system('make clean')
    os.system('make')
    out_cases = {}
    heatmap_z = np.full([len(piston_cases),len(schmidt_cases)],np.nan)
    for j,sch_c in enumerate(schmidt_cases):
        for i,p_c in enumerate(piston_cases):
            trial = '%i_%i'%(sch_c,p_c)
            print('Running: ',sch_c,p_c)
            system_call = "./kei_CO2_test.exe %i %i %d %d %d %i %g> ph_out.csv"%(sch_c,p_c,wind,dic,alk,days,dilution)
            print(system_call)
            os.system(system_call)
            df = pd.read_csv("ph_out.csv",header=None)
            out_cases[trial] = df[2].values
            heatmap_z[i,j] = df[2].values[-1]
    df_trial = pd.DataFrame(out_cases)
    df_trial.to_csv('ts_'+save_str+'.csv')
    q95 = np.quantile(df_trial.to_numpy(),[0.05,0.5,0.95],axis=1)
    hours = np.arange(len(q95[0,:]))/24.
    #plt.fill_between(hours, q95[0,:], q95[2,:], alpha=0.2, label="5th-95th Quantiles")
    fig=plt.gcf()
    #plt.plot(hours, q95[1,:], label="Median")
    plt.ylim([5.4,8.1])
    plt.xlabel('Days')
    plt.ylabel('pH')
    plt.title(title)
    for c in df_trial.columns:
        plt.plot(hours, df_trial[c].values,alpha=0.5, linewidth=1.0, label=c)
        #plt.plot(hours, df_trial[c].values,color='gray',alpha=0.5,linewidth=0.5,label=c)
    plt.legend()
    plt.savefig('ts_'+save_str+'.png',dpi=400,bbox_inches='tight')
    #plt.close()

    # fig2,ax = heatmap(['Schmidt\nMARBL','Schmidt\nSalt','Schmidt\nCubic'],
    #         ['Wanninkhof 1992','Wanninkhof 2014','Ho et al., 2011','Ho et al., 2016',
    #             'Raymond and Cole, 2001','Borge et al., 2004','Rosentreter et al., 2016'],
    #         heatmap_z,clim=[6,8],title=title,plot_float=True,figsize=(5.5,5),cax_title='pH')
    # plt.tight_layout()
    # plt.savefig('heatmap_'+save_str+'.png',dpi=400,bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close()
        #plt.close(fig2)

#run_plot_CO2_test()
#exit()

# dilution=0.5
# for wind in [1.0,3.0,6.0]:
#     for dic,alk in [[2250.,1500.],[3000.,1500.],[10000.,1500],[1500+300.,300.,]]:
#         for days in [7,30]:
#             print('Wind: %d | DIC: %d | Alk: %d | Days: %i | Dilution: %d'%(wind,dic,alk,days,dilution))
#             run_plot_CO2_test(False,wind,dic,alk,days,dilution)

if __name__ == "__main__":
    dilution=0.01
    for wind in [4.0]:
        for dic,alk in [[10000.,1500]]:
            for days in [30]:
                print('Wind: %d | DIC: %d | Alk: %d | Days: %i | Dilution: %d'%(wind,dic,alk,days,dilution))
                run_plot_CO2_test(True,wind,dic,alk,days,dilution)
