import React, { createContext, useContext, useState } from 'react';

const AppContext = createContext(null);

export function AppProvider({ children }) {
  const [user,         setUser]         = useState(null);
  const [pipelineStep, setPipelineStep] = useState(0);
  // 0=none,1=dataset,2=features,3=ml,4=shap,5=lime
  return (
    <AppContext.Provider value={{ user, setUser, pipelineStep, setPipelineStep }}>
      {children}
    </AppContext.Provider>
  );
}

export const useApp = () => useContext(AppContext);
