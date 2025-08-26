import React,{useState} from 'react'
import LivenessCapture from './components/LivenessCapture.jsx'

export default function App(){
  const [result,setResult]=useState(null)
  return (
    <div className="min-h-screen w-full bg-slate-50">
      <div className="container-pro py-10 space-y-6">
        <div>
          <h1 className="text-3xl font-semibold tracking-tight text-gray-800">Liveness Check</h1>
        </div>

        <div className="w-full max-w-none">
          <div className="col-span-12 lg:col-span-7">
            <LivenessCapture onComplete={setResult}/>
          </div>
          {/* <div className="col-span-12 lg:col-span-5"> */}
            {/* Right panel is rendered inside the component to avoid overlap issues */}
          {/* </div> */}
        </div>
      </div>
    </div>
  )
}
