# Supported models
MODELS = ['MicroCRM',
          'Lotka_Volterra']

MODELS_MATRICES = {'MicroCRM' :
                        ['C', 'D', 'E'],
                   'Lotka_Volterra' :
                        ['mu', 'alpha']
                  }

DEFAULT_PARAMS = {'MicroCRM' :
                        {'m_max':.8, 'm_d':0.1, 'g':1, 'l':0.8, 'tau':1, 'r':1, 'nreg':10, 'nhill':2, 'sigma_max':5, 'Rss':1000, 'm':None,
                         'C':None,'E':None,'D':None,
                         'intake':'linear', 'supply':'external', 'regulation':'independent', 'cost':'arctan'},
                  'Lotka_Volterra' :
                        {}
                 }

PARAMS_DIMS = {'MicroCRM' :
                        {('S','M','M'): ['D'], ('S','M'): ['C', 'E'], ('S','S'): ['alpha'], ('S',): ['m','g','m_max','m_d'], ('M',): ['r','tau','Rss','l', 'sigma_max']},
                        # {'SxMxM':['D'], 'SxM':['C', 'E'], 'SxS':['alpha'], 'S':['m','g','m_max'], 'M':['w','r','tau','Rss','l']},
               'Lotka_Volterra' :
                        {('S','S'): ['alpha'], ('S',): ['mu']}
                        #{'SxS':['alpha'], 'S':['mu']}
              }