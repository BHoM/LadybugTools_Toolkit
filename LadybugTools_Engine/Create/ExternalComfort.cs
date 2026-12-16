/*
 * This file is part of the Buildings and Habitats object Model (BHoM)
 * Copyright (c) 2015 - 2027, the respective contributors. All rights reserved.
 *
 * Each contributor holds copyright over their respective contributions.
 * The project versioning (Git) records all such contribution source information.
 *                                           
 *                                                                              
 * The BHoM is free software: you can redistribute it and/or modify         
 * it under the terms of the GNU Lesser General Public License as published by  
 * the Free Software Foundation, either version 3.0 of the License, or          
 * (at your option) any later version.                                          
 *                                                                              
 * The BHoM is distributed in the hope that it will be useful,              
 * but WITHOUT ANY WARRANTY; without even the implied warranty of               
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the                 
 * GNU Lesser General Public License for more details.                          
 *                                                                            
 * You should have received a copy of the GNU Lesser General Public License     
 * along with this code. If not, see <https://www.gnu.org/licenses/lgpl-3.0.html>.      
 */

using BH.Engine.Adapter;
using BH.Engine.LadybugTools;
using BH.oM.Adapter;
using BH.oM.Base.Attributes;
using BH.oM.LadybugTools;
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Text;

namespace BH.Engine.LadyBugTools
{
    public static partial class Create
    {
        [Description("Create an ExternalComfort object from an epw file, a simulation identifier, two materials and a typology (without a SimulationResult).")]
        [Input("epwFile", "The epw file that the created SimulationResult is based on.")]
        [Input("identifier", "The unique identifier for the created SimulationResult.")]
        [Input("groundMaterial", "The material to use for the ground in the simulation.")]
        [Input("shadeMaterial", "The material to use for the shade in the simulation.")]
        [Input("typology", "The typology to use.")]
        [Output("externalComfort", "The unpopulated external comfort.")]
        public static ExternalComfort ExternalComfort(FileSettings epwFile, string identifier, IEnergyMaterialOpaque groundMaterial, IEnergyMaterialOpaque shadeMaterial, Typology typology)
        {
            return new ExternalComfort()
            {
                SimulationResult = SimulationResult(epwFile, identifier, groundMaterial, shadeMaterial),
                Typology = typology
            };
        }

        [Description("Create an ExternalComfort object from an existing SimulationResult and a Typology.")]
        [Input("simulationResult", "The existing simulation result to use for this external comfort.")]
        [Input("typology", "The typology to use.")]
        [Output("externalComfort", "The unpopulated external comfort.")]
        public static ExternalComfort ExternalComfort(SimulationResult simulationResult, Typology typology)
        {
            return new ExternalComfort()
            {
                SimulationResult = simulationResult,
                Typology = typology
            };
        }
    }
}


