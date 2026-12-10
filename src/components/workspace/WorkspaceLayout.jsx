import { Suspense, useEffect, useState } from 'react'
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import { AnimatePresence, motion } from 'framer-motion'
import { refreshServiceStatus, useServiceStatus } from '../../services/serviceStatus.js'
import { subscribeRequestCacheErrors } from '../../services/requestCache.js'
import WorkspaceErrorBoundary from './WorkspaceErrorBoundary.jsx'
import { Activity, Bot, ChevronLeft, ChevronRight, Command, FileText, GitCompareArrows, LayoutDashboard, Lightbulb, Menu, MessageSquareText, MoreHorizontal, Network, Search, Settings, ShieldCheck, Sparkles, X, Bell, Check, ChevronDown, TrendingUp, Microscope } from 'lucide-react'
import '../../styles/workspaceRefinement.css'
import { IS_SHOWCASE_MODE, IS_REMOTE_MODE } from '../../services/appMode.js'
import '../../styles/showcase.css'

const groups = [
  { label:'WORKSPACE', items:[['Overview','/app',LayoutDashboard],['Documents','/app/documents',FileText]] },
  { label:'INTELLIGENCE', items:[['NLP Analysis','/app/nlp',Activity],['Semantic Search','/app/search',Search],['AI Assistant','/app/assistant',MessageSquareText],['Compare Papers','/app/compare',GitCompareArrows],['Knowledge Discovery','/app/knowledge',Network],['Research Trends','/app/trends',TrendingUp],['Research Gaps','/app/research-gaps',Microscope],['Research Insights','/app/insights',Lightbulb]] },
  { label:'SYSTEM', items:[['Settings','/app/settings',Settings]] },
]
const titles = { '/app':'Overview','/app/documents':'Research Documents','/app/nlp':'Natural Language Processing','/app/search':'Semantic Search','/app/assistant':'AI Research Assistant','/app/compare':'Paper Comparison','/app/knowledge':'Knowledge Discovery','/app/trends':'Research Trends','/app/research-gaps':'Research Gap Candidates','/app/gaps':'Research Gap Candidates','/app/insights':'Research Insights','/app/settings':'Settings' }
const serviceName = IS_SHOWCASE_MODE ? 'Showcase' : IS_REMOTE_MODE ? 'Remote demo' : 'Local RAG'

function Sidebar({collapsed,setCollapsed,mobileOpen,setMobileOpen,assistantStatus,serviceState}) {
  const statusLabel=IS_SHOWCASE_MODE?'Read-only showcase':serviceState?.stale?(assistantStatus?.rag_available?'Ready · last known':'Unavailable · last known'):serviceState?.phase==='unreachable'?'Status temporarily unreachable':assistantStatus?.rag_available?'Ready':assistantStatus?'Unavailable':'Checking status'
  return <>
    {mobileOpen&&<button className="ws-scrim" onClick={()=>setMobileOpen(false)} aria-label="Close navigation"/>}
    <aside className={`ws-sidebar ${collapsed?'is-collapsed':''} ${mobileOpen?'mobile-open':''}`}>
      <div className="ws-brand-row"><Link to="/" className="ws-brand" onClick={()=>setMobileOpen(false)}><span className="ws-brand-icon"><Command size={18}/></span>{!collapsed&&<span><b>Context<span>IQ</span></b><small>RESEARCH INTELLIGENCE</small></span>}</Link><button className="ws-icon-button ws-mobile-close" onClick={()=>setMobileOpen(false)} aria-label="Close navigation"><X size={17}/></button></div>
      <div className="ws-workspace-switch"><span className="workspace-avatar"><Command size={14}/></span>{!collapsed&&<><span className="workspace-name">Research space<small>Personal workspace</small></span><ChevronDown size={14}/></>}</div>
      <nav className="ws-nav" aria-label="Workspace navigation">{groups.map(group=><section className="ws-nav-group" key={group.label}><div className="ws-nav-label">{!collapsed?group.label:<span/>}</div>{group.items.map(([label,to,Icon])=><NavLink key={to} to={to} end={to==='/app'} title={collapsed?label:undefined} onClick={()=>setMobileOpen(false)} className={({isActive})=>`ws-nav-link ${isActive?'active':''}`}><Icon size={17}/>{!collapsed&&<span>{label}</span>}</NavLink>)}</section>)}</nav>
      <div className="ws-sidebar-bottom"><div className="ws-ai-mini" title={statusLabel}><span className={`ai-status-dot ${assistantStatus?.rag_available?'rag-online-dot':''}`}/>{!collapsed&&<span><b>{serviceName}</b><small>{statusLabel}</small></span>}<span className="ai-not-connected">{!collapsed?(IS_SHOWCASE_MODE?'DEMO':assistantStatus?.rag_available?'ON':serviceState?.phase==='unreachable'?'…':'OFF'):''}</span></div><div className="ws-user-row"><span className="user-avatar">R</span>{!collapsed&&<span className="user-label"><b>Researcher</b><small>Demo account</small></span>}{!collapsed&&<MoreHorizontal size={17} className="muted-icon"/>}</div></div>
      <button className="ws-collapse" onClick={()=>setCollapsed(!collapsed)} aria-label={collapsed?'Expand sidebar':'Collapse sidebar'} title={collapsed?'Expand sidebar':'Collapse sidebar'}>{collapsed?<ChevronRight size={15}/>:<ChevronLeft size={15}/>}</button>
    </aside>
  </>
}

function Header({title,mobileOpen,setMobileOpen,assistantStatus,serviceState}) {
  const [search,setSearch]=useState(''),[open,setOpen]=useState('')
  const navigate=useNavigate(),location=useLocation()
  const submit=e=>{e.preventDefault();if(search.trim())navigate(`/app/documents?search=${encodeURIComponent(search.trim())}`)}
  const statusLabel=IS_SHOWCASE_MODE?'Read-only showcase':serviceState?.stale?(assistantStatus?.rag_available?'Ready · stale':'Unavailable · stale'):serviceState?.phase==='unreachable'?'Temporarily unreachable':assistantStatus?.rag_available?'Ready':assistantStatus?'Unavailable':'Checking'
  return <header className="ws-header"><div className="ws-header-left"><button className="ws-icon-button ws-menu-button" onClick={()=>setMobileOpen(!mobileOpen)} aria-label={mobileOpen?'Close navigation':'Open navigation'}>{mobileOpen?<X size={19}/>:<Menu size={19}/>}</button><div className="ws-heading"><div className="ws-breadcrumb"><Link to="/app">Workspace</Link><span>/</span><b>{title}</b></div><h1>{title}</h1></div></div><div className="ws-header-actions"><form className="ws-search" onSubmit={submit}><Search size={15}/><input aria-label="Search research documents" placeholder="Search papers…" value={search} onChange={e=>setSearch(e.target.value)}/><kbd>↵</kbd></form><div className="ws-action-wrap"><button className="ws-icon-button notification-button" aria-label="Notifications" onClick={()=>setOpen(open==='notifications'?'':'notifications')}><Bell size={17}/><i/></button>{open==='notifications'&&<div className="ws-popover notification-popover"><b>Notifications</b><p>You’re all caught up.</p><small>Demo workspace · Notifications will appear here.</small></div>}</div><div className="ws-status" title={serviceState?.error || ''}><span className={`ai-status-dot ${assistantStatus?.rag_available?'rag-online-dot':''}`}/><span>{serviceName}</span><b>{statusLabel}</b></div><div className="ws-action-wrap"><button className="ws-profile-button" onClick={()=>setOpen(open==='profile'?'':'profile')} aria-label="Open profile menu"><span className="user-avatar">R</span><ChevronDown size={13}/></button>{open==='profile'&&<div className="ws-popover profile-popover"><b>Researcher</b><small>Demo account</small><Link to="/app/settings" onClick={()=>setOpen('')}>Account settings <Settings size={14}/></Link><Link to="/" onClick={()=>setOpen('')}>Back to ContextIQ <ChevronRight size={14}/></Link></div>}</div></div></header>
}

export default function WorkspaceLayout(){
  const [collapsed,setCollapsed]=useState(() => localStorage.getItem('contextiq.sidebar-collapsed') === 'true'),[mobileOpen,setMobileOpen]=useState(false)
  const [backgroundRefreshError,setBackgroundRefreshError]=useState('')
  const serviceState=useServiceStatus()
  const assistantStatus=serviceState.value
  const location=useLocation(),title=titles[location.pathname]||'Research Workspace'
  useEffect(()=>{refreshServiceStatus();if(IS_SHOWCASE_MODE)return undefined;let timer;const tick=()=>{if(document.visibilityState==='visible')refreshServiceStatus()};timer=window.setInterval(tick,60000);document.addEventListener('visibilitychange',tick);return()=>{window.clearInterval(timer);document.removeEventListener('visibilitychange',tick)}},[])
  useEffect(()=>subscribeRequestCacheErrors(()=>setBackgroundRefreshError('A background refresh failed. The last saved view is still shown.')),[])
  useEffect(()=>{localStorage.setItem('contextiq.sidebar-collapsed',String(collapsed))},[collapsed])
  useEffect(()=>{
    const save=()=>sessionStorage.setItem(`contextiq.scroll.${location.pathname}`,String(window.scrollY))
    window.addEventListener('scroll',save,{passive:true})
    const saved=Number(sessionStorage.getItem(`contextiq.scroll.${location.pathname}`)||0)
    requestAnimationFrame(()=>window.scrollTo(0,saved))
    return()=>{save();window.removeEventListener('scroll',save)}
  },[location.pathname])
  return <div className={`workspace-shell ${collapsed?'sidebar-collapsed':''}`}><Sidebar collapsed={collapsed} setCollapsed={setCollapsed} mobileOpen={mobileOpen} setMobileOpen={setMobileOpen} assistantStatus={assistantStatus} serviceState={serviceState}/><div className="ws-main"><Header title={title} mobileOpen={mobileOpen} setMobileOpen={setMobileOpen} assistantStatus={assistantStatus} serviceState={serviceState}/><main className="ws-content">{IS_SHOWCASE_MODE&&<div className="showcase-mode-banner" role="note"><b>READ-ONLY SHOWCASE</b><span>All displayed records and outputs are synthetic examples. No backend, database, local AI model, upload or processing job is connected.</span></div>}{IS_REMOTE_MODE&&<div className="remote-mode-banner" role="note"><b>PRIVATE DEMONSTRATION</b><span>Remote documents and analyses are isolated to your authorized account on this host.</span></div>}{backgroundRefreshError&&<div className="ws-background-refresh-notice" role="status">{backgroundRefreshError}<button type="button" onClick={()=>setBackgroundRefreshError('')} aria-label="Dismiss refresh notice">×</button></div>}<AnimatePresence mode="wait" initial={false}><motion.div key={location.pathname} className="ws-page-transition" initial={{opacity:0,y:8}} animate={{opacity:1,y:0}} exit={{opacity:0,y:-5}} transition={{duration:.18}}><WorkspaceErrorBoundary><Suspense fallback={<div className="route-loading" role="status"><span/><span/><span/>Loading {title.toLowerCase()}…</div>}><Outlet/></Suspense></WorkspaceErrorBoundary></motion.div></AnimatePresence></main></div></div>
}
