import React, {useEffect, useState} from 'react';
import Particles, {initParticlesEngine} from '@tsparticles/react';
import {loadSlim} from '@tsparticles/slim';

/** The moving graph behind the hero: nodes drift, near ones are joined, the pointer pulls edges to itself. */
export default function GraphParticles({className}: {className?: string}) {
  const [ready, setReady] = useState(false);

  useEffect(() => {
    initParticlesEngine(loadSlim).then(() => setReady(true));
  }, []);

  if (!ready) return null;
  const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const edge = '#5cc3e8'; // the hero stays navy in both themes

  return (
    <Particles
      id="graph-particles"
      className={className}
      options={{
        fullScreen: {enable: false},
        fpsLimit: 60,
        detectRetina: true,
        particles: {
          number: {value: 90, density: {enable: true, width: 1200, height: 700}},
          color: {value: [edge, edge, '#f29f3d']},
          size: {value: {min: 2, max: 5}},
          opacity: {value: 0.8},
          links: {enable: true, color: edge, distance: 150, opacity: 0.35},
          move: {enable: !still, speed: 0.9, outModes: {default: 'bounce'}},
        },
        interactivity: {
          detectsOn: 'window',
          events: {onHover: {enable: !still, mode: 'grab'}, onClick: {enable: !still, mode: 'push'}},
          modes: {grab: {distance: 220, links: {opacity: 0.9}}, push: {quantity: 3}},
        },
      }}
    />
  );
}
