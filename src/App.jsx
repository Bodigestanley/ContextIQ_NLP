import React, { lazy, Suspense } from 'react'
import { Navigate, Route, Routes } from 'react-router-dom'
import WorkspaceLayout from './components/workspace/WorkspaceLayout.jsx'
import { IS_SHOWCASE_MODE } from './services/appMode.js'

const LandingPage = lazy(() => import('./pages/LandingPage.jsx'))
const OverviewPage = lazy(() => import('./pages/workspace/OverviewPage.jsx'))
const DocumentsPage = lazy(() => import('./pages/workspace/DocumentsPage.jsx'))
const NLPPage = lazy(() => import('./pages/workspace/NLPPage.jsx'))
const SemanticSearchPage = lazy(() => import('./pages/workspace/SemanticSearchPage.jsx'))
const AssistantPage = lazy(() => import('./pages/workspace/AssistantPage.jsx'))
const ComparePage = lazy(() => import('./pages/workspace/ComparePage.jsx'))
const KnowledgePage = lazy(() => import('./pages/workspace/KnowledgePage.jsx'))
const TrendsPage = lazy(() => import('./pages/workspace/TrendsPage.jsx'))
const ResearchGapsPage = lazy(() => import('./pages/workspace/ResearchGapsPage.jsx'))
const InsightsPage = lazy(() => import('./pages/workspace/InsightsPage.jsx'))
const SettingsPage = lazy(() => import('./pages/workspace/SettingsPage.jsx'))
const ShowcasePage = lazy(() => import('./pages/workspace/ShowcasePage.jsx'))

function RouteLoading(){return <div className="route-loading" role="status"><span/><span/><span/>Loading workspace…</div>}

export default function App(){
  return <Suspense fallback={<RouteLoading/>}><Routes>
    <Route path="/" element={<LandingPage/>}/>
    <Route path="/app" element={<WorkspaceLayout/>}>
      {IS_SHOWCASE_MODE ? <><Route index element={<ShowcasePage/>}/><Route path="*" element={<ShowcasePage/>}/></> : <>
      <Route index element={<OverviewPage/>}/>
      <Route path="documents" element={<DocumentsPage/>}/>
      <Route path="nlp" element={<NLPPage/>}/>
      <Route path="search" element={<SemanticSearchPage/>}/>
      <Route path="assistant" element={<AssistantPage/>}/>
      <Route path="compare" element={<ComparePage/>}/>
      <Route path="knowledge" element={<KnowledgePage/>}/>
      <Route path="trends" element={<TrendsPage/>}/>
      <Route path="research-gaps" element={<ResearchGapsPage/>}/>
      <Route path="gaps" element={<ResearchGapsPage/>}/>
      <Route path="insights" element={<InsightsPage/>}/>
      <Route path="settings" element={<SettingsPage/>}/>
      </>}
    </Route>
    <Route path="*" element={<Navigate to="/" replace/>}/>
  </Routes></Suspense>
}
